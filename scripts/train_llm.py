#!/usr/bin/env python3
"""Train ZoAR for LLM LoRA fine-tuning (OPT + GLUE-style classification)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoar.config_loader import LLM_DEFAULTS, merge_config
from zoar.runners import run_llm

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ZoAR LLM LoRA fine-tuning")
    p.add_argument("--model-name", type=str, default="facebook/opt-125m")
    p.add_argument("--dataset", type=str, default="glue", choices=["glue", "csv"])
    p.add_argument("--task", type=str, default="sst2")
    p.add_argument("--train-file", type=str, default=None, help="CSV with text,label columns")
    p.add_argument("--text-col", type=str, default="text")
    p.add_argument("--label-col", type=str, default="label")
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--T", type=int, default=500)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--N", type=int, default=15)
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument(
        "--update-rule",
        type=str,
        default="r_adazo",
        choices=["r_adazo", "zo_adamm", "zo_sgd"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--vanilla-zoo", action="store_true")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--output-dir", type=str, default="outputs/llm_zoar")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (CLI overrides YAML)")
    return p.parse_args()


def _cli_to_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "task": args.task,
        "train_file": args.train_file,
        "text_col": args.text_col,
        "label_col": args.label_col,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "T": args.T,
        "K": args.K,
        "N": args.N,
        "mu": args.mu,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "update_rule": args.update_rule,
        "seed": args.seed,
        "device": args.device,
        "use_vanilla_zoo": args.vanilla_zoo,
        "log_every": args.log_every,
        "output_dir": args.output_dir,
        "save_every": args.save_every,
    }


def run(cfg: Mapping[str, Any]) -> dict:
    """Programmatic entrypoint used by run_from_config."""
    return run_llm(cfg)


def main() -> None:
    args = parse_args()
    cfg = dict(LLM_DEFAULTS)

    if args.config:
        from zoar.config_loader import load_yaml, resolve_config_path

        yaml_cfg = load_yaml(resolve_config_path(args.config, project_root=ROOT))
        cfg.update(yaml_cfg)

    cfg.update(_cli_to_cfg(args))
    cfg = merge_config(cfg, mode="llm")
    run(cfg)


if __name__ == "__main__":
    main()
