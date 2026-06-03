"""YAML config loading and mode detection for ZoAR training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional

import yaml

SYNTHETIC_DEFAULTS: Dict[str, Any] = {
    "mode": "synthetic",
    "func": "quadratic",
    "dim": 100,
    "T": 500,
    "K": 4,
    "N": 2,
    "mu": 0.01,
    "lr": 0.001,
    "beta1": 0.9,
    "beta2": 0.999,
    "zeta": 1e-8,
    "update_rule": "r_adazo",
    "seed": 42,
    "device": "cpu",
    "init_scale": 1.0,
    "use_vanilla_zoo": False,
    "log_every": 50,
    "output": None,
}

LLM_DEFAULTS: Dict[str, Any] = {
    "mode": "llm",
    "model_name": "facebook/opt-125m",
    "dataset": "glue",
    "task": "sst2",
    "train_file": None,
    "text_col": "text",
    "label_col": "label",
    "max_length": 128,
    "batch_size": 16,
    "T": 500,
    "K": 2,
    "N": 15,
    "mu": 0.01,
    "lr": 5e-5,
    "beta1": 0.9,
    "beta2": 0.999,
    "zeta": 1e-8,
    "update_rule": "r_adazo",
    "lora_r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "target_modules": ["q_proj", "v_proj"],
    "seed": 42,
    "device": None,
    "use_vanilla_zoo": False,
    "log_every": 10,
    "save_every": 100,
    "output_dir": "outputs/llm_zoar",
}


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Config root must be a mapping, got {type(raw).__name__}")
    return raw


def parse_override(spec: str) -> tuple[str, Any]:
    """
    Parse CLI override like 'lr=0.001' or 'use_vanilla_zoo=true'.
    """
    if "=" not in spec:
        raise ValueError(f"Invalid override '{spec}', expected key=value")
    key, _, value = spec.partition("=")
    key = key.strip()
    value = value.strip()
    if not key:
        raise ValueError(f"Invalid override '{spec}', empty key")

    lowered = value.lower()
    if lowered in {"true", "yes", "1"}:
        return key, True
    if lowered in {"false", "no", "0"}:
        return key, False
    try:
        if "." in value or "e" in lowered:
            return key, float(value)
        return key, int(value)
    except ValueError:
        return key, value


def apply_overrides(cfg: MutableMapping[str, Any], overrides: List[str]) -> Dict[str, Any]:
    """Apply key=value overrides onto a config copy."""
    merged = dict(cfg)
    for spec in overrides:
        key, value = parse_override(spec)
        merged[key] = value
    return merged


def detect_mode(cfg: Mapping[str, Any]) -> str:
    """Detect training mode from explicit field or config keys."""
    mode = cfg.get("mode")
    if mode:
        mode = str(mode).lower()
        if mode not in {"synthetic", "llm"}:
            raise ValueError(f"Unknown mode '{mode}', expected 'synthetic' or 'llm'")
        return mode

    if "func" in cfg:
        return "synthetic"
    if "model_name" in cfg:
        return "llm"

    raise ValueError(
        "Cannot detect mode: set 'mode: synthetic|llm' or include 'func' / 'model_name'"
    )


def merge_config(cfg: Mapping[str, Any], mode: Optional[str] = None) -> Dict[str, Any]:
    """Merge user config with mode-specific defaults."""
    resolved_mode = mode or detect_mode(cfg)
    defaults = SYNTHETIC_DEFAULTS if resolved_mode == "synthetic" else LLM_DEFAULTS
    merged = {**defaults, **dict(cfg)}
    merged["mode"] = resolved_mode
    return merged


def resolve_config_path(config: str | Path, project_root: Optional[Path] = None) -> Path:
    """Resolve config path relative to project root or configs/."""
    path = Path(config).expanduser()
    if path.exists():
        return path.resolve()

    root = project_root or Path(__file__).resolve().parents[1]
    candidates = [
        root / path,
        root / "configs" / path,
        root / "configs" / f"{path.name}",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(
        f"Config not found: {config} (tried {', '.join(str(c) for c in candidates)})"
    )
