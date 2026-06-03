#!/usr/bin/env python3
"""Train ZoAR on synthetic benchmark functions (quadratic, Ackley, Levy, Rosenbrock)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from zoar.config_loader import SYNTHETIC_DEFAULTS, merge_config
from zoar.runners import run_synthetic
from zoar.synthetic import SYNTHETIC_FUNCTIONS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ZoAR synthetic function training")
    p.add_argument("--func", type=str, default="quadratic", choices=list(SYNTHETIC_FUNCTIONS))
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--T", type=int, default=500)
    p.add_argument("--K", type=int, default=4)
    p.add_argument("--N", type=int, default=2)
    p.add_argument("--mu", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.999)
    p.add_argument("--zeta", type=float, default=1e-8)
    p.add_argument(
        "--update-rule",
        type=str,
        default="r_adazo",
        choices=["r_adazo", "zo_adamm", "zo_sgd"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--init-scale", type=float, default=1.0)
    p.add_argument("--vanilla-zoo", action="store_true", help="Use Vanilla ZOO baseline (Eq. 2)")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--output", type=str, default=None, help="JSON path to save training log")
    p.add_argument("--config", type=str, default=None, help="Optional YAML config (CLI overrides YAML)")
    return p.parse_args()


def _cli_to_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "func": args.func,
        "dim": args.dim,
        "T": args.T,
        "K": args.K,
        "N": args.N,
        "mu": args.mu,
        "lr": args.lr,
        "beta1": args.beta1,
        "beta2": args.beta2,
        "zeta": args.zeta,
        "update_rule": args.update_rule,
        "seed": args.seed,
        "device": args.device,
        "init_scale": args.init_scale,
        "use_vanilla_zoo": args.vanilla_zoo,
        "log_every": args.log_every,
        "output": args.output,
    }


def run(cfg: Mapping[str, Any]) -> dict:
    """Programmatic entrypoint used by run_from_config."""
    return run_synthetic(cfg)


def main() -> None:
    args = parse_args()
    cfg = dict(SYNTHETIC_DEFAULTS)

    if args.config:
        from zoar.config_loader import load_yaml, resolve_config_path

        yaml_cfg = load_yaml(resolve_config_path(args.config, project_root=ROOT))
        cfg.update(yaml_cfg)

    cfg.update({k: v for k, v in _cli_to_cfg(args).items() if v is not None})
    cfg = merge_config(cfg, mode="synthetic")
    run(cfg)


if __name__ == "__main__":
    main()
