"""Regression tests for the 10 remaining CDM-1 fixes."""

import json
import sqlite3
from unittest.mock import MagicMock

import pytest
import torch

from cdm.cognitive.engine import CognitiveEngine
from cdm.execution.audit import AuditTrailManager
from cdm.execution.tools.file_tool import validate_sandbox_root
from cdm.gate.policy_gate import GateDecisionType, PolicyGate, ProposedAction
from cdm.learning.feedback import FeedbackCollector, FeedbackEvent
from cdm.memory.embedder import SemanticMemoryEmbedder
from cdm.synthesis.document_retriever import DocumentKnowledgeRetriever
from research.benchmarks.compare_engines import run_comparison
from research.training.train_decision import load_and_merge_training_data


def test_1_retrain_merges_staged_feedback_into_training_data(tmp_path):
    db_path = tmp_path / "fb.db"
    collector = FeedbackCollector(db_path=str(db_path))
    collector.record_feedback(
        FeedbackEvent(
            tenant_id="t1",
            decision_id="dec_fb_1",
            predicted_decision={"decision": "auto_resolve", "text": "Verified feedback sample"},
            predicted_outcome={"binary_outcome_probability": 0.9},
            verified_actual_outcome={"monetary_value_usd": 25.0},
            decision_success=True,
            discrepancy_score=0.0,
            review_status="verified",
            reviewer_id="auditor_1",
        )
    )
    staged_path = tmp_path / "staged.jsonl"
    staged = collector.stage_feedback_dataset(str(staged_path), min_events=1)
    assert staged["staged"] is True

    base_only = load_and_merge_training_data("research/datasets/train.jsonl", staged_feedback_path=None)
    merged = load_and_merge_training_data("research/datasets/train.jsonl", staged_feedback_path=str(staged_path))
    assert len(merged) == len(base_only) + 1
    assert merged[-1].example_id.startswith("FB-")


def test_2_embedder_full_768_dim_and_document_retriever_uses_embedder():
    mock_enc = MagicMock()
    mock_enc.parameters.return_value = iter([torch.nn.Parameter(torch.zeros(1))])
    seq = torch.ones((1, 4, 768), dtype=torch.float32)
    mock_enc.transformer.return_value = (seq,)
    mock_tok = MagicMock(
        return_value={
            "input_ids": torch.ones((1, 4), dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1, 1, 0]], dtype=torch.long),
        }
    )

    emb = SemanticMemoryEmbedder(language_encoder=mock_enc, tokenizer=mock_tok, dim=16, use_neural=True)
    vec, mode = emb.embed_with_metadata("SLA policy refund rules")
    assert mode == "transformer"
    assert len(vec) == 768

    retriever = DocumentKnowledgeRetriever(embedder=emb)
    assert retriever.vector_store is not None
    assert retriever.vector_store.embedder is emb
    any_rec = next(iter(retriever.vector_store.records.values()))
    assert len(any_rec.vector) == 768
    assert any_rec.metadata.get("embedding_mode") == "transformer_mean_pool"


def test_3_world_model_trains_from_audit_trail_at_startup(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    audit_dir = data_dir / "agent_runs"
    audit_dir.mkdir(parents=True)
    monkeypatch.setenv("CDM_DATA_DIR", str(data_dir))

    lines = [
        json.dumps(
            {
                "action": "mitigate_load",
                "state_before": {"sla_remaining_hours": float(10 + i), "load": 0.9},
                "state_after": {"sla_remaining_hours": float(20 + i), "load": 0.2},
            }
        )
        for i in range(12)
    ]
    (audit_dir / "transitions.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    engine = CognitiveEngine(db_path=str(tmp_path / "cog.db"))
    assert engine.world_model.transition_predictor.is_trained is True

    wm = engine._get_or_create_world_model("tenant_a", "sess_1")
    wm.set_environment_metric("sla_remaining_hours", 10.0)
    wm.set_environment_metric("load", 0.9)
    sim = wm.simulate_transition("mitigate_load")
    assert sim.simulated_state["transition_mitigate_load"]["mode"] == "learned_transition_predictor"
    assert sim.environment_metrics["load"] < 0.5


def test_4_and_5_compare_engines_skips_missing_neural_and_reports_distinct_cases(tmp_path):
    report = run_comparison(
        train_path="research/datasets/train.jsonl",
        test_path="research/datasets/test.jsonl",
        model_path=str(tmp_path / "missing_weights"),
    )
    assert report["sample_size"] == 200
    assert report["distinct_sample_size"] >= 60
    assert report["engines"]["cdm_neural"]["status"] == "unavailable"
    for k in ("logistic_regression", "gradient_boosting", "rule_fallback"):
        assert report["engines"][k]["n"] == 200
        assert report["distinct_engines"][k]["n"] >= 60


def test_7_validate_sandbox_root_rejects_root_and_direct_child():
    with pytest.raises(RuntimeError):
        validate_sandbox_root("/")
    if __import__("os").name != "nt":
        with pytest.raises(RuntimeError):
            validate_sandbox_root("/sandbox")
    else:
        with pytest.raises(RuntimeError):
            validate_sandbox_root("C:\\")
        with pytest.raises(RuntimeError):
            validate_sandbox_root("C:\\sandbox")


def test_8_policy_gate_cent_keys_divided_by_100():
    gate = PolicyGate()
    # 60,000 cents = $600 -> above default $500 approval limit, below hard cap
    dec_approval = gate.evaluate(
        ProposedAction(tool="issue_refund", args={"amount_cents": 60000}, reason="refund"),
        tenant_id="t_cent",
    )
    assert dec_approval.decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL

    # 2,000,000 cents = $20,000 -> above $10,000 hard cap -> BLOCK
    dec_block = gate.evaluate(
        ProposedAction(tool="issue_refund", args={"fee_cents": 2000000}, reason="refund"),
        tenant_id="t_cent",
    )
    assert dec_block.decision == GateDecisionType.BLOCK


def test_10_audit_global_run_index_detects_whole_run_deletion(tmp_path, monkeypatch):
    monkeypatch.setenv("CDM_HMAC_SECRET", "test-hmac-secret-at-least-32-bytes-long!!")
    mgr = AuditTrailManager(audit_dir=str(tmp_path / "audit"))
    mgr.record_step(
        run_id="run_del_1",
        step_number=1,
        tenant_id="t1",
        proposed_action={"tool": "repo_search", "arguments": {}},
        gate_decision={"decision": "allow", "risk_score": 0.1},
    )
    ok_before, issues_before = mgr.verify_all_runs()
    assert ok_before, issues_before

    # Simulate attacker deleting BOTH the run's .jsonl file AND its SQLite head row
    import os
    os.remove(mgr._get_run_file("run_del_1"))
    with sqlite3.connect(mgr.head_db_path) as conn:
        conn.execute("DELETE FROM audit_run_heads WHERE run_id = ?", ("run_del_1",))
        conn.commit()

    ok_after, issues_after = mgr.verify_run_index()
    assert not ok_after
    assert any("run_del_1" in msg for msg in issues_after)
