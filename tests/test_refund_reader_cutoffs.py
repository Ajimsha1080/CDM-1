"""Per-question cut-offs, the fine-tuned encoder's integrity check, and a contrast test set kept apart from training."""

import hashlib
import json
import random

import numpy as np
import pytest

from cdm.workflows.refund import FACT_QUESTIONS, Answer
from cdm.workflows.refund_reader import HEADS_FILE, META_FILE, RefundReader
from scripts import make_ai_refund_messages as gen
from scripts.train_refund_reader import pick_thresholds


def _saved(tmp_path, threshold, extra=None):
    heads = {"mean": np.zeros(3), "std": np.ones(3)}
    for q in FACT_QUESTIONS:
        heads[f"{q}.weight"], heads[f"{q}.bias"] = np.eye(3) * 5, np.zeros(3)
        heads[f"{q}.classes"] = np.array(["no", "unknown", "yes"], dtype="U8")
    np.savez(tmp_path / HEADS_FILE, **heads)
    digest = hashlib.sha256((tmp_path / HEADS_FILE).read_bytes()).hexdigest()
    meta = {"threshold": threshold, "heads_sha256": digest, **(extra or {})}
    (tmp_path / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    return str(tmp_path)


def test_each_question_uses_its_own_cut_off(tmp_path):
    strict = {q: 0.6 for q in FACT_QUESTIONS} | {"item_problem": 0.999}
    reader = RefundReader.load(_saved(tmp_path, strict), None, None)
    facts = reader.read_embedded(["it"], np.array([[0.0, 0.0, 1.0]]))
    assert facts["item_problem"].answer == Answer.UNKNOWN
    assert facts["wants_refund"].answer == Answer.YES


def test_a_missing_cut_off_is_refused(tmp_path):
    with pytest.raises(ValueError, match="No cut-off"):
        RefundReader.load(_saved(tmp_path, {"wants_refund": 0.6}), None, None)


def test_a_changed_fine_tuned_encoder_is_refused(tmp_path):
    encoder = tmp_path / "encoder"
    encoder.mkdir()
    (encoder / "model.safetensors").write_bytes(b"not the trained weights")
    path = _saved(tmp_path, 0.6, {"encoder_dir": "encoder", "encoder_sha256": "0" * 64})
    with pytest.raises(ValueError, match="checksum"):
        RefundReader.load(path, None, None)


def test_cut_offs_trade_wrong_claims_for_unknowns():
    classes = np.array(["no", "unknown", "yes"])
    # Confident rows are right; the 0.7 rows are wrong. Rejecting them costs nothing, keeping them costs 3 each.
    probs = np.array([[0.0, 0.0, 1.0]] * 4 + [[0.7, 0.0, 0.3]] * 2)
    truth = ["yes"] * 4 + ["yes"] * 2
    assert pick_thresholds(probs, classes, truth) > 0.7


def test_contrast_test_set_is_marked_and_kept_apart_from_training():
    with open("research/datasets/ai_made_refund_contrast_test.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert rows and all(r["synthetic"] is True for r in rows)
    assert all(r[q] in ("yes", "no", "unknown") for r in rows for q in FACT_QUESTIONS)
    trained = {t.lower() for t, _ in gen.contrast_sentences(random.Random(5))}
    assert not trained & {r["text"].lower() for r in rows}
    words = " ".join(r["text"].lower() for r in rows)
    # The test uses defects and people that the paired training sentences never use
    for held_out in ("shattered", "burnt", "stained", "cousin", "neighbour", "dad"):
        assert held_out in words
        assert held_out not in gen.CONTRAST_DEFECTS + gen.CONTRAST_PEOPLE
