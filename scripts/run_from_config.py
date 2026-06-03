#!/usr/bin/env python3
"""One-click ZoAR launcher: load YAML config and run training (+ optional eval)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoar.config_loader import apply_overrides, load_yaml, merge_config, resolve_config_path
from zoar.runners import run_llm, run_synthetic

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run ZoAR training from a YAML config file",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/run_from_config.py --config configs/synthetic_quadratic.yaml
  python scripts/run_from_config.py --config llm_opt_lora.yaml --set T=100 --set lr=1e-4
  python scripts/run_from_config.py --config synthetic_quadratic.yaml --eval
        """,
    )
    p.add_argument(
        "--config",
        "-c",
        type=str,
        required=True,
        help="YAML config path (absolute, or relative to ZoAR/ / configs/)",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override config value, e.g. --set T=200 --set lr=0.002",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print merged config and exit without training",
    )
    p.add_argument(
        "--eval",
        action="store_true",
        help="Run evaluation after training completes",
    )
    p.add_argument(
        "--eval-split",
        type=str,
        default="validation",
        help="Evaluation split for LLM mode (default: validation)",
    )
    p.add_argument(
        "--eval-output",
        type=str,
        default=None,
        help="Optional JSON path for evaluation metrics",
    )
    return p.parse_args()


def run_eval(cfg: dict, eval_split: str = "validation") -> dict:
    """Run post-training evaluation based on mode."""
    from zoar.eval_utils import eval_llm, eval_synthetic

    mode = cfg["mode"]
    if mode == "synthetic":
        output = cfg.get("output")
        if not output:
            logger.warning("Synthetic eval skipped: no 'output' path in config")
            return {}
        return eval_synthetic(
            {
                "func": cfg["func"],
                "dim": cfg["dim"],
                "checkpoint": output,
                "device": cfg["device"],
            }
        )

    model_path = str(Path(cfg["output_dir"]) / "final")
    return eval_llm(
        {
            "model_path": model_path,
            "task": cfg["task"],
            "split": eval_split,
            "batch_size": cfg["batch_size"],
            "max_length": cfg["max_length"],
        }
    )


def main() -> None:
    args = parse_args()

    config_path = resolve_config_path(args.config, project_root=ROOT)
    raw_cfg = load_yaml(config_path)
    raw_cfg = apply_overrides(raw_cfg, args.set)
    cfg = merge_config(raw_cfg)

    logger.info("Loaded config: %s", config_path)
    logger.info("Mode: %s", cfg["mode"])

    if args.dry_run:
        printable = {k: v for k, v in cfg.items() if not k.startswith("_")}
        print(json.dumps(printable, indent=2, ensure_ascii=False))
        return

    if cfg["mode"] == "synthetic":
        run_synthetic(cfg)
        eval_checkpoint = cfg.get("output")
    else:
        import torch

        if cfg.get("device") is None:
            cfg["device"] = "cuda" if torch.cuda.is_available() else "cpu"

        run_llm(cfg)
        eval_checkpoint = str(Path(cfg["output_dir"]) / "final")

    if args.eval:
        logger.info("Running post-training evaluation...")
        metrics = run_eval(cfg, eval_split=args.eval_split)
        logger.info("Eval metrics: %s", metrics)

        eval_out = args.eval_output
        if eval_out is None and cfg["mode"] == "synthetic" and cfg.get("output"):
            eval_out = str(Path(cfg["output"]).with_suffix(".eval.json"))
        elif eval_out is None and cfg["mode"] == "llm":
            eval_out = str(Path(cfg["output_dir"]) / "eval.json")

        if eval_out and metrics:
            out_path = Path(eval_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)
            logger.info("Saved eval metrics to %s", out_path)

    logger.info("Done. Artifacts: %s", eval_checkpoint)


if __name__ == "__main__":
    main()
