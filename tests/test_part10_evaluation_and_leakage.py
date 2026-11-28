"""Regression tests for Part 10: leakage checker and honest benchmark guards."""

import json
from pathlib import Path
import pytest

from scripts.check_leakage import check_leakage, normalize_template, token_jaccard
from cdm.evaluation.benchmark import CDM1BenchmarkRunner


def test_check_leakage_passes_on_rebuilt_dataset_splits():
    passed, violations = check_leakage(
        Path("research/datasets/train.jsonl"),
        Path("research/datasets/val.jsonl"),
        Path("research/datasets/test.jsonl"),
        jaccard_threshold=0.6,
    )
    assert passed, f"Unexpected dataset leakage: {violations[:5]}"


def test_check_leakage_catches_id_swapped_and_high_jaccard_leaks(tmp_path):
    train = tmp_path / "train.jsonl"
    val = tmp_path / "val.jsonl"
    test = tmp_path / "test.jsonl"

    train.write_text(
        json.dumps({"example_id": "T1", "input_text": "Customer order CUST-SYN-1001 arrived with broken packaging."}) + "\n",
        encoding="utf-8",
    )
    val.write_text(
        json.dumps({"example_id": "V1", "input_text": "Customer order CUST-SYN-9999 arrived with broken packaging."}) + "\n",
        encoding="utf-8",
    )
    test.write_text(
        json.dumps({"example_id": "TE1", "input_text": "Completely unrelated network outage on router."}) + "\n",
        encoding="utf-8",
    )

    passed, violations = check_leakage(train, val, test, jaccard_threshold=0.6)
    assert not passed
    assert any("V1" in v for v in violations)


def test_benchmark_refuses_neural_report_without_real_weights(tmp_path):
    empty_model_dir = tmp_path / "missing_weights"
    empty_model_dir.mkdir()
    with pytest.raises(RuntimeError, match="Refusing to report neural benchmark results"):
        CDM1BenchmarkRunner(model_path=str(empty_model_dir), use_neural=True)
