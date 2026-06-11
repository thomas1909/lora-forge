"""Curation, splits sans fuite, tracking, sweep, harness d'éval base vs tuné."""

from pathlib import Path

import pytest

from lora_forge.config import load_config, sweep_grid
from lora_forge.data import (
    assert_no_leakage,
    clean,
    load_benchmark,
    load_examples,
    near_duplicates,
    split,
    to_chat_format,
)
from lora_forge.evalharness import compare, evaluate_domain, headline
from lora_forge.models import BaseModelStub, FineTunedStub
from lora_forge.tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]


def test_clean_removes_bad_examples():
    raw = load_examples(ROOT / "data" / "raw_examples.jsonl")
    cleaned = clean(raw)
    # invalid label, empty input and the exact duplicate must be gone
    assert len(cleaned) == len(raw) - 3
    assert all(ex.output in ("resiliation", "confidentialite",
                             "responsabilite", "paiement") for ex in cleaned)


def test_near_duplicate_detection():
    raw = load_examples(ROOT / "data" / "raw_examples.jsonl")
    pairs = near_duplicates(raw, threshold=0.95)
    assert pairs, "the planted duplicate pair must be detected"


def test_split_is_grouped_and_leak_free():
    cleaned = clean(load_examples(ROOT / "data" / "raw_examples.jsonl"))
    ds = split(cleaned)
    assert_no_leakage(ds)
    n_train, n_val, n_test = ds.sizes()
    assert n_train + n_val + n_test == len(cleaned)
    assert n_train >= n_val and n_train >= n_test
    # determinism: same seed -> same split
    ds2 = split(cleaned)
    assert [e.input for e in ds.train] == [e.input for e in ds2.train]


def test_chat_format():
    cleaned = clean(load_examples(ROOT / "data" / "raw_examples.jsonl"))
    msg = to_chat_format(cleaned[0])["messages"]
    assert [m["role"] for m in msg] == ["system", "user", "assistant"]


def test_config_and_sweep():
    cfg = load_config(ROOT / "configs" / "lora_r16.yaml")
    assert cfg.lora.rank == 16 and cfg.lora.alpha == 32
    runs = sweep_grid(cfg, ranks=[8, 16, 32], lrs=[1e-4, 2e-4], epoch_options=[1, 3])
    assert len(runs) == 12
    assert all(r.lora.alpha == 2 * r.lora.rank for r in runs)


def test_tracker_roundtrip_and_comparison(tmp_path):
    tracker = Tracker(tmp_path)
    run_a = tracker.start_run("r8", {"rank": 8})
    tracker.log_metric(run_a, "val_loss", 100, 0.9)
    tracker.log_metric(run_a, "val_loss", 200, 0.7)
    tracker.finish(run_a, "ckpt/a")
    run_b = tracker.start_run("r16", {"rank": 16})
    tracker.log_metric(run_b, "val_loss", 100, 0.5)
    tracker.finish(run_b, "ckpt/b")
    table = tracker.comparison_table("val_loss")
    assert table[0]["run"] == "r16"  # lower final loss first


def test_eval_harness_base_vs_tuned():
    benchmark = load_benchmark(ROOT / "data" / "benchmark.json")
    base_report = evaluate_domain(BaseModelStub(), benchmark.domain_cases)
    tuned_report = evaluate_domain(FineTunedStub(), benchmark.domain_cases)
    assert tuned_report.accuracy > base_report.accuracy
    comparison = compare(BaseModelStub(), FineTunedStub(), benchmark)
    assert comparison.improvement_pct_points > 20
    assert comparison.helped, "tuning must fix concrete cases"
    # The stub forgets some arithmetic: the check must notice the drop exists
    assert comparison.general_tuned_accuracy <= comparison.general_base_accuracy
    assert "Fine-tuning LoRA" in headline(comparison)


def test_train_fails_cleanly_without_gpu_stack():
    from lora_forge.train import train
    cfg = load_config(ROOT / "configs" / "lora_r16.yaml")
    cfg.dataset_path = str(ROOT / "data" / "raw_examples.jsonl")
    with pytest.raises(RuntimeError, match="uv sync --extra train"):
        train(cfg)
