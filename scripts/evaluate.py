#!/usr/bin/env python3
"""Evaluate a ZoAR fine-tuned model or synthetic optimization result."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoar.eval_utils import eval_llm, eval_synthetic
from zoar.synthetic import SYNTHETIC_FUNCTIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ZoAR evaluation")
    p.add_argument("--mode", type=str, required=True, choices=["synthetic", "llm"])
    p.add_argument("--func", type=str, default="quadratic", choices=list(SYNTHETIC_FUNCTIONS))
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--checkpoint", type=str, default=None, help="JSON with final theta or train log")
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--model-path", type=str, default=None)
    p.add_argument("--task", type=str, default="sst2")
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "synthetic":
        metrics = eval_synthetic(
            {
                "func": args.func,
                "dim": args.dim,
                "checkpoint": args.checkpoint,
                "device": args.device,
            }
        )
    else:
        metrics = eval_llm(
            {
                "model_path": args.model_path,
                "task": args.task,
                "split": args.split,
                "batch_size": args.batch_size,
                "max_length": args.max_length,
            }
        )

    logger.info("Evaluation results: %s", metrics)

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)
        logger.info("Saved to %s", args.output)


if __name__ == "__main__":
    main()
