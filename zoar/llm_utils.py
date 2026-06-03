"""LLM fine-tuning utilities for ZoAR (LoRA + forward-only loss)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def setup_lora_model(
    model_name: str,
    task: str = "classification",
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.0,
    target_modules: Optional[List[str]] = None,
    num_labels: int = 2,
    device: str = "cpu",
    torch_dtype: Optional[torch.dtype] = None,
) -> Tuple[nn.Module, Any]:
    """
    Load a HuggingFace model with LoRA adapters for ZoAR fine-tuning.

    Requires: transformers, peft
    """
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if target_modules is None:
        target_modules = ["q_proj", "v_proj"]

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch_dtype or (torch.float16 if device != "cpu" else torch.float32)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        torch_dtype=dtype,
    )
    if hasattr(model.config, "pad_token_id") and model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="SEQ_CLS",
    )
    model = get_peft_model(model, lora_config)

    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "lora" in name.lower():
            param.requires_grad = True

    model.to(device)
    model.eval()

    return model, tokenizer


def make_classification_loss_fn(
    model: nn.Module,
    batch: Dict[str, torch.Tensor],
) -> Callable[[], torch.Tensor]:
    """Return a closure that computes cross-entropy loss for one batch."""

    def loss_fn() -> torch.Tensor:
        outputs = model(**batch)
        return outputs.loss if hasattr(outputs, "loss") and outputs.loss is not None else outputs[0]

    return loss_fn


def tokenize_glue_batch(
    tokenizer: Any,
    examples: Dict[str, List],
    text_key: str = "sentence",
    text_pair_key: Optional[str] = None,
    label_key: str = "label",
    max_length: int = 128,
    device: str = "cpu",
) -> Dict[str, torch.Tensor]:
    """Tokenize a batch of GLUE-style examples."""
    if text_pair_key and text_pair_key in examples:
        encoded = tokenizer(
            examples[text_key],
            examples[text_pair_key],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
    else:
        encoded = tokenizer(
            examples[text_key],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
    batch = {k: v.to(device) for k, v in encoded.items()}
    if label_key in examples:
        labels = examples[label_key]
        if not isinstance(labels, torch.Tensor):
            labels = torch.tensor(labels, device=device)
        batch["labels"] = labels.to(device)
    return batch
