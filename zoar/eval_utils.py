"""Evaluation utilities for synthetic and LLM ZoAR runs."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader

from zoar.llm_utils import tokenize_glue_batch
from zoar.synthetic import SYNTHETIC_FUNCTIONS, make_synthetic_theta

logger = logging.getLogger(__name__)


def eval_synthetic(cfg: Mapping[str, Any]) -> dict:
    func = cfg["func"]
    dim = int(cfg["dim"])
    device = cfg.get("device", "cpu")
    checkpoint = cfg.get("checkpoint")

    theta = make_synthetic_theta(dim, device=device)
    if checkpoint:
        ckpt = json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        if "theta" in ckpt:
            theta.data.copy_(torch.tensor(ckpt["theta"], device=device))
        elif "history" in ckpt and ckpt["history"]:
            logger.info("Loaded train log; reporting final logged loss")
            return {"final_logged_loss": ckpt["history"][-1].get("loss")}

    loss_fn = SYNTHETIC_FUNCTIONS[func](theta)
    with torch.no_grad():
        loss = float(loss_fn().item())
    return {"loss": loss, "func": func, "dim": dim}


def eval_llm(cfg: Mapping[str, Any]) -> dict:
    model_path = cfg.get("model_path")
    if not model_path:
        raise ValueError("model_path required for llm evaluation")

    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    base_name = model_path
    try:
        cfg_path = Path(model_path) / "adapter_config.json"
        if cfg_path.exists():
            base_name = json.loads(cfg_path.read_text(encoding="utf-8"))["base_model_name_or_path"]
    except Exception:
        pass

    model = AutoModelForSequenceClassification.from_pretrained(base_name)
    model = PeftModel.from_pretrained(model, model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()

    from datasets import load_dataset

    task = cfg["task"]
    split = cfg.get("split", "validation")
    batch_size = int(cfg.get("batch_size", 16))
    max_length = int(cfg.get("max_length", 128))

    if task == "sst2":
        ds = load_dataset("glue", "sst2", split=split)
        text_key, label_key = "sentence", "label"
        text_pair_key = None
    elif task == "copa":
        ds = load_dataset("super_glue", "copa", split=split)
        text_key, text_pair_key, label_key = "premise", "choice1", "label"
    else:
        raise ValueError(f"Unsupported task: {task}")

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
            max_length=max_length,
            device=device,
        )

    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate_fn)
    correct, total, total_loss = 0, 0, 0.0

    with torch.no_grad():
        for batch in loader:
            outputs = model(**batch)
            loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
            logits = outputs.logits
            preds = logits.argmax(dim=-1)
            labels = batch["labels"]
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += float(loss.item()) * labels.size(0)

    accuracy = correct / max(total, 1)
    avg_loss = total_loss / max(total, 1)
    return {
        "task": task,
        "split": split,
        "accuracy": accuracy,
        "loss": avg_loss,
        "num_samples": total,
    }
