"""Regression tests for Part 11: DecisionEngine, engine comparison, learning loop, mean-pooled embeddings, and learned world model."""

import json
import torch
from unittest.mock import MagicMock

from cdm.inference.engines import (
    RuleFallbackEngine,
    create_decision_engine,
    mask_prohibited_scores,
)
from cdm.learning.feedback import FeedbackCollector, FeedbackEvent
from cdm.memory.embedder import SemanticMemoryEmbedder
from cdm.retrieval.vector_store import PersistentVectorStore
from cdm.world_model.world_model import WorldModel
from research.benchmarks.compare_engines import run_comparison
from research.training.train_decision import evaluate_regression_gate


def test_rule_fallback_engine_and_prohibited_masking(monkeypatch):
    monkeypatch.setenv("CDM_DECISION_ENGINE", "rule_fallback")
    engine = create_decision_engine()
    assert isinstance(engine, RuleFallbackEngine)

    res = engine.decide(
        text="Customer requests refund for damaged item",
        structured_features={"monetary_value_usd": 50.0, "sentiment_score": -0.6},
        task="choice",
        candidates=["issue_refund", "auto_resolve", "escalate_to_tier2"],
        prohibited_actions=["issue_refund"],
    )
    assert res.calibrated is False
    assert res.mode == "rule_fallback"
    assert res.selected_candidate != "issue_refund"
    assert res.decision != "issue_refund"
    if res.candidate_scores:
        assert res.candidate_scores["issue_refund"] == float("-inf")

    masked = mask_prohibited_scores({"a": 0.9, "b": 0.2}, ["a"])
    assert masked["a"] == float("-inf")
    assert masked["b"] == 0.2


def test_compare_engines_reports_metrics_and_cis(tmp_path):
    out_file = tmp_path / "compare.json"
    report = run_comparison(
        train_path="research/datasets/train.jsonl",
        test_path="research/datasets/test.jsonl",
        model_path=str(tmp_path / "no_weights"),
        output_path=str(out_file),
    )
    assert out_file.exists()
    assert report["sample_size"] == 200
    assert report["distinct_sample_size"] >= 60
    for key in ("logistic_regression", "gradient_boosting", "rule_fallback"):
        m = report["engines"][key]
        assert m["n"] == 200
        dm = report["distinct_engines"][key]
        assert dm["n"] >= 60
        assert 0.0 <= m["accuracy"] <= 1.0
        assert len(m["accuracy_95ci"]) == 2
        assert 0.0 <= m["macro_f1"] <= 1.0
        assert 0.0 <= m["ece"] <= 1.0
    assert report["engines"]["cdm_neural"]["status"] == "unavailable"


def test_stage_feedback_dataset_and_regression_gate(tmp_path):
    db_path = tmp_path / "fb.db"
    collector = FeedbackCollector(db_path=str(db_path))
    ev = FeedbackEvent(
        tenant_id="t1",
        decision_id="dec_1",
        predicted_decision={"decision": "auto_resolve"},
        predicted_outcome={"binary_outcome_probability": 0.9},
        verified_actual_outcome={"monetary_value_usd": 20.0},
        decision_success=True,
        discrepancy_score=0.0,
        review_status="verified",
        reviewer_id="auditor_1",
    )
    collector.record_feedback(ev)

    staged_path = tmp_path / "staged.jsonl"
    res = collector.stage_feedback_dataset(str(staged_path), min_events=1)
    assert res["staged"] is True
    assert res["count"] == 1
    assert staged_path.exists()

    # Regression gate: candidate beats baseline vs does not beat baseline
    from cdm.data.curated_corpus import load_dataset_from_disk
    val_subset = load_dataset_from_disk("research/datasets/val.jsonl")[:4]

    class _DummyModel(torch.nn.Module):
        def __init__(self, win_class: int):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.win_class = win_class

        def forward(self, input_ids, **kwargs):
            b = input_ids.shape[0]
            logits = torch.full((b, 2), -5.0)
            logits[:, self.win_class] = 5.0
            return {"decision": {"binary_logits": logits}}

    # val_subset has both classes, or at least one differs if we flip win_class
    cand = _DummyModel(win_class=val_subset[0].target_decision.binary_decision or 0)
    base = _DummyModel(win_class=1 - (val_subset[0].target_decision.binary_decision or 0))
    passed, details = evaluate_regression_gate(cand, base, val_subset[:1])
    assert passed is True
    assert details["candidate_accuracy"] > details["baseline_accuracy"]

    rejected, r_details = evaluate_regression_gate(base, cand, val_subset[:1])
    assert rejected is False
    assert "did not beat" in r_details["reason"]


def test_embedder_mean_pooling_and_vector_store_fallback():
    # Mock encoder returning distinct token embeddings so mean pooling != CLS token
    mock_enc = MagicMock()
    mock_enc.parameters.return_value = iter([torch.nn.Parameter(torch.zeros(1))])
    seq = torch.zeros((1, 4, 16), dtype=torch.float32)
    seq[0, 0, :] = 0.0  # CLS token is zeros
    seq[0, 1, 0] = 2.0  # Attended token
    seq[0, 2, 1] = 2.0  # Attended token
    mock_enc.transformer.return_value = (seq,)
    mock_tok = MagicMock(
        return_value={
            "input_ids": torch.ones((1, 4), dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.long),
        }
    )

    emb = SemanticMemoryEmbedder(language_encoder=mock_enc, tokenizer=mock_tok, dim=16, use_neural=True)
    vec, mode = emb.embed_with_metadata("test query")
    assert mode == "transformer"
    assert abs(vec[0] - vec[1]) < 1e-5 and vec[0] > 0.5  # Mean-pooled non-zero

    store_neural = PersistentVectorStore(dimension=16, embedder=emb)
    rec_id = store_neural.add_document("d1", "Title", "Body")
    assert store_neural.records[rec_id].metadata["embedding_mode"] == "transformer_mean_pool"

    store_fb = PersistentVectorStore(dimension=16)
    rec_fb = store_fb.add_document("d2", "Title", "Body")
    assert store_fb.records[rec_fb].metadata["embedding_mode"] == "hash_fallback"


def test_world_model_learned_transition_predictor(tmp_path):
    wm = WorldModel()
    wm.set_environment_metric("sla_remaining_hours", 10.0)
    # Fallback hand-written transition when not enough audit data
    sim_fb = wm.simulate_transition("escalate_to_tier2")
    assert sim_fb.environment_metrics["sla_remaining_hours"] == 5.0

    # Write 12 synthetic (state, action, next_state) transitions to audit dir
    audit_file = tmp_path / "transitions.jsonl"
    lines = []
    for i in range(12):
        lines.append(
            json.dumps(
                {
                    "action": "custom_mitigate",
                    "state_before": {"sla_remaining_hours": float(10 + i), "risk_index": 0.8},
                    "state_after": {"sla_remaining_hours": float(20 + i), "risk_index": 0.2},
                }
            )
        )
    audit_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    trained = wm.train_from_audit_trail(str(tmp_path), min_samples=10)
    assert trained is True
    sim_learned = wm.simulate_transition("custom_mitigate")
    assert sim_learned.simulated_state["transition_custom_mitigate"]["mode"] == "learned_transition_predictor"
    assert sim_learned.environment_metrics["risk_index"] < 0.5
