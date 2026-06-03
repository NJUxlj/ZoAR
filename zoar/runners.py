"""Training entrypoints callable from YAML config or CLI scripts."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping

import torch
from torch.utils.data import DataLoader

from zoar.config_loader import LLM_DEFAULTS, SYNTHETIC_DEFAULTS, merge_config
from zoar.llm_utils import make_classification_loss_fn, setup_lora_model, tokenize_glue_batch
from zoar.optimizer import UpdateRule
from zoar.perturb import ParamManager
from zoar.synthetic import SYNTHETIC_FUNCTIONS, make_synthetic_theta
from zoar.trainer import ZoARConfig, ZoARTrainer

logger = logging.getLogger(__name__)


def _as_namespace(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(cfg)


def run_synthetic(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Run ZoAR on a synthetic benchmark from a config dict."""
    merged = merge_config(cfg, mode="synthetic")
    args = {**SYNTHETIC_DEFAULTS, **merged}

    torch.manual_seed(int(args["seed"]))
    device = args["device"]
    theta = make_synthetic_theta(
        int(args["dim"]),
        init_scale=float(args["init_scale"]),
        device=device,
    )
    param_manager = ParamManager([theta])

    func_name = args["func"]
    if func_name not in SYNTHETIC_FUNCTIONS:
        raise ValueError(f"Unknown func '{func_name}', choices: {list(SYNTHETIC_FUNCTIONS)}")

    loss_fn = SYNTHETIC_FUNCTIONS[func_name](theta)

    config = ZoARConfig(
        lr=float(args["lr"]),
        mu=float(args["mu"]),
        K=int(args["K"]),
        N=int(args["N"]),
        T=int(args["T"]),
        beta1=float(args["beta1"]),
        beta2=float(args["beta2"]),
        zeta=float(args["zeta"]),
        update_rule=UpdateRule(str(args["update_rule"])),
        seed=int(args["seed"]),
        use_vanilla_zoo=bool(args["use_vanilla_zoo"]),
        log_every=int(args["log_every"]),
    )

    trainer = ZoARTrainer(
        param_manager=param_manager,
        loss_fn_factory=lambda: loss_fn,
        config=config,
    )

    log_records = []
    initial_loss = float(loss_fn().item())
    logger.info("Initial loss: %.6f (func=%s, dim=%d)", initial_loss, func_name, args["dim"])

    def on_step(result):
        log_records.append(
            {
                "step": result.step,
                "loss": result.loss_at_theta,
                "baseline": result.baseline,
                "grad_norm": result.grad_norm,
                "history_size": result.history_size,
            }
        )

    results = trainer.train(callback=on_step)
    final_loss = results[-1].loss_at_theta if results else initial_loss
    logger.info("Final loss: %.6f", final_loss or 0.0)

    summary = {
        "config": args,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "history": log_records,
    }

    output = args.get("output")
    if output:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info("Saved log to %s", out_path)

    return summary


def _load_glue_dataset(task: str, split: str = "train"):
    from datasets import load_dataset

    if task == "sst2":
        ds = load_dataset("glue", "sst2", split=split)
        return ds, "sentence", None, "label", 2
    if task == "copa":
        ds = load_dataset("super_glue", "copa", split=split)
        return ds, "premise", "choice1", "label", 2
    raise ValueError(f"Unsupported task: {task}")


def _load_csv_dataset(path: str, text_col: str, label_col: str):
    import pandas as pd
    from datasets import Dataset

    df = pd.read_csv(path)
    ds = Dataset.from_pandas(df[[text_col, label_col]])
    num_labels = int(df[label_col].nunique())
    return ds, text_col, None, label_col, num_labels


def _batch_iterator(dataloader: DataLoader) -> Iterator[dict]:
    while True:
        for batch in dataloader:
            yield batch


def run_llm(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Run ZoAR LLM LoRA fine-tuning from a config dict."""
    merged = merge_config(cfg, mode="llm")
    args = {**LLM_DEFAULTS, **merged}

    if args.get("device") is None:
        args["device"] = "cuda" if torch.cuda.is_available() else "cpu"

    torch.manual_seed(int(args["seed"]))

    if args["dataset"] == "glue":
        train_ds, text_key, text_pair_key, label_key, num_labels = _load_glue_dataset(args["task"])
    else:
        if not args.get("train_file"):
            raise ValueError("train_file required when dataset=csv")
        train_ds, text_key, text_pair_key, label_key, num_labels = _load_csv_dataset(
            args["train_file"], args["text_col"], args["label_col"]
        )

    model, tokenizer = setup_lora_model(
        model_name=args["model_name"],
        lora_r=int(args["lora_r"]),
        lora_alpha=int(args["lora_alpha"]),
        lora_dropout=float(args.get("lora_dropout", 0.0)),
        target_modules=args.get("target_modules"),
        num_labels=num_labels,
        device=args["device"],
    )

    param_manager = ParamManager.from_module(model, trainable_only=True)
    logger.info("Trainable LoRA parameters: %d", param_manager.total_numel)

    def collate_fn(examples):
        batch_dict = {
            text_key: [ex[text_key] for ex in examples],
            label_key: [ex[label_key] for ex in examples],
        }
        if text_pair_key:
            batch_dict[text_pair_key] = [ex[text_pair_key] for ex in examples]
        return tokenize_glue_batch(
            tokenizer,
            batch_dict,
            text_key=text_key,
            text_pair_key=text_pair_key,
            label_key="labels",
            max_length=int(args["max_length"]),
            device=args["device"],
        )

    dataloader = DataLoader(
        train_ds,
        batch_size=int(args["batch_size"]),
        shuffle=True,
        collate_fn=collate_fn,
    )
    data_iter = _batch_iterator(dataloader)

    config = ZoARConfig(
        lr=float(args["lr"]),
        mu=float(args["mu"]),
        K=int(args["K"]),
        N=int(args["N"]),
        T=int(args["T"]),
        beta1=float(args["beta1"]),
        beta2=float(args["beta2"]),
        zeta=float(args["zeta"]),
        update_rule=UpdateRule(str(args["update_rule"])),
        seed=int(args["seed"]),
        use_vanilla_zoo=bool(args["use_vanilla_zoo"]),
        log_every=int(args["log_every"]),
    )

    current_batch = {"batch": next(data_iter)}

    def loss_fn_factory():
        batch = current_batch["batch"]
        return make_classification_loss_fn(model, batch)

    accelerator = None
    try:
        from accelerate import Accelerator

        accelerator = Accelerator()
        model = accelerator.prepare(model)
    except ImportError:
        logger.warning("accelerate not installed; running single-process")

    trainer = ZoARTrainer(
        param_manager=param_manager,
        loss_fn_factory=loss_fn_factory,
        config=config,
        accelerator=accelerator,
    )

    output_dir = Path(args["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_records = []

    for t in range(int(args["T"])):
        current_batch["batch"] = next(data_iter)
        result = trainer.train_step()

        log_records.append(
            {
                "step": result.step,
                "loss": result.loss_at_theta,
                "baseline": result.baseline,
                "grad_norm": result.grad_norm,
                "history_size": result.history_size,
            }
        )

        if (t + 1) % int(args["log_every"]) == 0:
            logger.info(
                "step=%d loss=%.4f baseline=%.4f |H|=%d",
                result.step,
                result.loss_at_theta or 0.0,
                result.baseline,
                result.history_size,
            )

        if (t + 1) % int(args["save_every"]) == 0:
            ckpt_dir = output_dir / f"checkpoint-{t + 1}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)

    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)

    summary = {"config": args, "history": log_records}
    with open(output_dir / "train_log.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info("Training complete. Model saved to %s", final_dir)
    return summary
