"""Tests for YAML config loading."""

from pathlib import Path

import pytest

from zoar.config_loader import (
    apply_overrides,
    detect_mode,
    load_yaml,
    merge_config,
    parse_override,
    resolve_config_path,
)

ROOT = Path(__file__).resolve().parents[1]


def test_parse_override_types():
    assert parse_override("lr=0.001") == ("lr", 0.001)
    assert parse_override("T=100") == ("T", 100)
    assert parse_override("use_vanilla_zoo=true") == ("use_vanilla_zoo", True)
    assert parse_override("task=sst2") == ("task", "sst2")


def test_detect_mode():
    assert detect_mode({"mode": "synthetic"}) == "synthetic"
    assert detect_mode({"func": "quadratic"}) == "synthetic"
    assert detect_mode({"model_name": "facebook/opt-125m"}) == "llm"


def test_load_synthetic_config():
    path = resolve_config_path("synthetic_quadratic.yaml", project_root=ROOT)
    cfg = merge_config(load_yaml(path))
    assert cfg["mode"] == "synthetic"
    assert cfg["func"] == "quadratic"
    assert cfg["K"] == 4


def test_apply_overrides():
    cfg = {"T": 500, "lr": 0.001}
    merged = apply_overrides(cfg, ["T=100", "use_vanilla_zoo=true"])
    assert merged["T"] == 100
    assert merged["use_vanilla_zoo"] is True


def test_resolve_config_by_short_name():
    path = resolve_config_path("llm_opt_lora.yaml", project_root=ROOT)
    assert path.name == "llm_opt_lora.yaml"
