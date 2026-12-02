"""Regression tests for defects found in the file-by-file review."""

import os
import subprocess

import pytest

from cdm.agent.loop import AgentControlLoop, AgentStore
from cdm.cognitive.engine import CognitiveEngine
from cdm.cognitive.state import WorldEntity, WorldState
from cdm.execution.audit import AuditTrailManager
from cdm.execution.tools.base import ToolResult
from cdm.execution.tools.engineering_tools import FileCreateTool, GitDiffTool, GitStatusTool
from cdm.execution.tools.file_tool import sanitize_tenant_id
from cdm.execution.verifier import OutcomeVerifier, VerificationSpec
from cdm.gate.policy_gate import GateDecisionType, PolicyGate, ProposedAction
from cdm.inference.pipeline import CognitiveDecisionModel
from cdm.inference.provenance import PredictionProvenance
from cdm.learning.feedback import FeedbackCollector
from cdm.llm.local_provider import MockLLMProvider
from cdm.memory.semantic import PolicyRule
from cdm.synthesis.document_retriever import DocumentKnowledgeRetriever
from cdm.synthesis.tool_orchestrator import WebRetrievalTool
from cdm.world_model.world_model import LearnedTransitionPredictor


@pytest.fixture
def engine(tmp_path):
    return CognitiveEngine(
        decision_model=CognitiveDecisionModel(is_fallback=True), db_path=str(tmp_path / "cog.db")
    )


@pytest.fixture
def loop(engine, tmp_path):
    return AgentControlLoop(
        llm_provider=MockLLMProvider(),
        cognitive_engine=engine,
        store=AgentStore(str(tmp_path / "agent.db")),
        audit_manager=AuditTrailManager(str(tmp_path / "audit")),
        sandbox_root=str(tmp_path / "sandbox"),
    )


@pytest.mark.parametrize("key", ["recent_payment", "percent_fee", "center_cost", "payment"])
def test_cent_substring_does_not_shrink_amount(key):
    res = PolicyGate().evaluate(ProposedAction(tool="issue_refund", args={key: 40000}))
    assert res.decision == GateDecisionType.BLOCK


@pytest.mark.parametrize("key", ["amount_cents", "amountCents", "refund_cent"])
def test_real_cent_keys_are_still_converted(key):
    res = PolicyGate().evaluate(ProposedAction(tool="issue_refund", args={key: 60000}))
    assert res.decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL


@pytest.mark.parametrize(
    "cmd", ["echo a;rm -rf x", "echo a\nrm -rf x", "echo a&curl x", "echo a|curl x", "echo a &>f curl x", "(curl x)"]
)
def test_unspaced_shell_operators_are_inspected(cmd):
    res = PolicyGate().evaluate(ProposedAction(tool="shell_exec", args={"command": cmd}))
    assert res.decision == GateDecisionType.BLOCK


@pytest.mark.parametrize("cmd", ["echo a 2>&1", "ls -la | wc -l", "pytest -q && echo ok"])
def test_legitimate_shell_commands_are_not_blocked(cmd):
    res = PolicyGate().evaluate(ProposedAction(tool="shell_exec", args={"command": cmd}))
    assert res.decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL


def test_gate_recognises_entity_by_real_world_name():
    world = WorldState()
    world.entities["incident_id_1"] = WorldEntity(
        entity_id="incident_id_1", entity_type="incident_id", properties={"name": "TICK-101"}
    )
    gate = PolicyGate()
    known = gate.evaluate(ProposedAction(tool="close_ticket", args={"ticket_id": "TICK-101"}), world_state=world)
    unknown = gate.evaluate(ProposedAction(tool="close_ticket", args={"ticket_id": "TICK-999"}), world_state=world)
    assert known.decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL
    assert unknown.decision == GateDecisionType.BLOCK


def _git(cwd, *args):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_git_tools_never_reach_a_parent_repository(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "secret.txt").write_text("SECRET")
    _git(tmp_path, "add", "secret.txt")
    sandbox = tmp_path / "sandboxes"
    sandbox.mkdir()
    for isolate in (False, True):
        status = GitStatusTool(sandbox_root=str(sandbox), isolate_tenants=isolate).execute({}, "t1").output
        diff = GitDiffTool(sandbox_root=str(sandbox), isolate_tenants=isolate).execute({"staged": True}, "t1").output
        assert "error" in status
        assert diff["diff"] == ""


def test_git_status_works_in_own_repository(tmp_path):
    _git(tmp_path, "init")
    (tmp_path / "a.txt").write_text("a")
    assert GitStatusTool(sandbox_root=str(tmp_path)).execute({}).output["untracked"] == ["a.txt"]


@pytest.mark.parametrize("path", [".git/config", "sub/.GIT/hooks/x", ".git./config", "git~1/config"])
def test_git_metadata_cannot_be_written(tmp_path, path):
    assert FileCreateTool(sandbox_root=str(tmp_path)).execute({"path": path, "content": "x"}).success is False


def test_distinct_tenants_get_distinct_sandbox_names():
    assert len({sanitize_tenant_id(t) for t in ("acme/eu", "acme_eu", "acme.eu.", "..", "__")}) == 5
    assert sanitize_tenant_id("acme_eu") == "acme_eu"


def test_same_file_from_two_tenants_stays_isolated():
    r = DocumentKnowledgeRetriever()
    for t in ("A", "B"):
        r.index_document({"doc_id": "d", "title": f"{t} title", "chunks": ["zebra quantum contract"]}, tenant_id=t)
    assert [p.title for p in r.retrieve("zebra quantum", tenant_id="A")] == ["A title"]
    assert r.delete_document("d", tenant_id="B") == 1
    assert [p.title for p in r.retrieve("zebra quantum", tenant_id="A")] == ["A title"]


def test_missing_targets_never_verify():
    for check in ("state_equals", "json_field_equals"):
        spec = VerificationSpec(check_type=check, target="nope")
        assert OutcomeVerifier.verify(spec, execution_output={}, world_state_metrics={}).verified is False


def test_audit_detects_deleted_and_truncated_index(tmp_path):
    mgr = AuditTrailManager(str(tmp_path / "a"))
    for rid in ("r1", "r2"):
        mgr.record_step(rid, 1, "t", {"tool": "x"}, {})
    assert mgr.verify_all_runs() == (True, [])
    lines = open(mgr.run_index_path, encoding="utf-8").read().splitlines(keepends=True)
    with open(mgr.run_index_path, "w", encoding="utf-8") as f:
        f.writelines(lines[:1])
    assert mgr.verify_all_runs()[0] is False
    os.remove(mgr.run_index_path)
    assert mgr.verify_all_runs()[0] is False
    mgr.record_step("r3", 1, "t", {"tool": "x"}, {})  # appending must not hide the gap
    assert mgr.verify_all_runs()[0] is False


def test_audit_transitions_are_signed_and_loadable(tmp_path):
    mgr = AuditTrailManager(str(tmp_path / "a"))
    mgr.record_step("r1", 1, "t", {"tool": "x"}, {}, state_before={"m": 1.0}, state_after={"m": 2.0})
    assert LearnedTransitionPredictor.load_transitions_from_audit(mgr.audit_dir) == [({"m": 1.0}, "x", {"m": 2.0})]
    assert mgr.verify_run("r1") == (True, [])
    path = mgr._get_run_file("r1")
    text = open(path, encoding="utf-8").read()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.replace('"m": 2.0', '"m": 9.0'))
    assert mgr.verify_run("r1")[0] is False


def test_rule_fallback_provenance_cannot_claim_neural_origin():
    prov = CognitiveDecisionModel(is_fallback=True).decide(text="hello").to_dict()["provenance"]
    assert prov["prediction_source"] == "rule_based_fallback"
    prov["prediction_source"] = "trained_model_prediction"
    assert PredictionProvenance.validate(prov)[1] == "rule_based_fallback"


def test_signed_risk_cannot_be_overridden(engine):
    out = CognitiveDecisionModel(is_fallback=True).decide(text="hello", task="choice").to_dict()["predicted_outcome"]
    world = WorldState()
    ok = engine.planning_engine._compute_action_risk("a", world, dict(out), "default_tenant", "choice")
    bad = engine.planning_engine._compute_action_risk("a", world, {**out, "predicted_risk": 0.99}, "default_tenant", "choice")
    assert ok[1] == "deterministic_heuristic"
    assert bad[1] == "unverified_caller_input"


def test_web_search_without_backend_fails_instead_of_fabricating():
    assert WebRetrievalTool().execute({"query": "anything"}).success is False


def test_longest_price_prefix_wins(monkeypatch):
    # No two current Groq names overlap, so the rule is checked on a table where one name contains the other
    import cdm.llm.base as base

    monkeypatch.delenv("CDM_LLM_PRICE_PER_MILLION", raising=False)
    monkeypatch.setattr(base, "PRICING_PER_MILLION", {"vendor/model": (2.5, 10.0), "vendor/model-mini": (0.15, 0.6)})
    assert MockLLMProvider().calculate_cost("vendor/model-mini", 10**6, 0) == 0.15
    assert MockLLMProvider().calculate_cost("vendor/model", 10**6, 0) == 2.5


def test_constraint_on_another_candidate_does_not_reject(engine):
    def run(candidates, sid):
        return engine.process(
            text="Customer asks about order status", candidates=candidates,
            constraints=["never issue_refund"], session_id=sid, tenant_id="t",
        )
    assert run(["auto_resolve", "issue_refund"], "s1").execution_status == "authorized"
    assert run(["issue_refund"], "s2").execution_status == "rejected"


def test_new_goals_replace_old_ones(engine):
    for goal in ("first", "second"):
        res = engine.process(text="hello there team", goals=[goal], session_id="g", tenant_id="t")
    assert [g.description for g in res.shared_state.working_memory.active_goals] == ["second"]


def test_clear_session_erases_state(engine):
    engine.process(text="private information", session_id="s", tenant_id="t")
    engine.clear_session("t", "s")
    assert engine.get_isolated_world_model("t", "s").get_state().observed_facts == {}
    assert engine.context_engine.get_history("s", "t") == []


def test_policy_rule_keeps_condition():
    rule = PolicyRule(
        rule_id="r", domain="d", condition_description="x", permitted_actions=[], prohibited_actions=["a"],
        condition={"amount": 1000},
    )
    assert PolicyRule.model_validate(rule.model_dump()).condition == {"amount": 1000}


def test_feedback_label_survives_and_reviewer_is_mandatory(tmp_path):
    col = FeedbackCollector(str(tmp_path / "f.db"))
    ev = col.record_feedback(decision_id="d", predicted_decision={"decision": "x"}, actual_outcome={}, is_success=False)
    with pytest.raises(ValueError):
        col.update_review_status(ev.event_id, "verified")
    col.update_review_status(ev.event_id, "verified", reviewer_id="jane", verified_target_label={"binary_decision": 1})
    stored = FeedbackCollector(str(tmp_path / "f.db")).stage_approved_fine_tuning_batch(1)[0]
    assert (stored.reviewer_id, stored.verified_target_label) == ("jane", {"binary_decision": 1})


def test_llm_outage_pauses_run(loop, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("provider down")
    monkeypatch.setattr(loop.llm, "complete", boom)
    run = loop.create_run("goal", "task", tenant_id="t")
    assert loop.step(run.run_id).status == "paused"
    assert loop.store.load_run(run.run_id).status == "paused"


def test_suspended_run_needs_acknowledgement_then_resumes_or_rejects(loop):
    run = loop.run_until_pause_or_finish(loop.create_run("read status", "read status", tenant_id="t").run_id)
    assert run.status == "waiting_for_approval" and run.pending_action is None
    assert loop.resume_run(run.run_id, resume_loop=False).status == "waiting_for_approval"
    resumed = loop.resume_run(run.run_id, resume_loop=False, acknowledged_by="op")
    assert resumed.status == "running"
    assert resumed.history[-1]["approved_by"] == "op"
    again = loop.run_until_pause_or_finish(loop.create_run("read status", "read status", tenant_id="t").run_id)
    assert loop.reject_pending(again.run_id).status == "rejected"


def test_acknowledgement_cannot_bypass_pending_action(loop):
    run = loop.create_run("g", "t", tenant_id="t")
    run.status, run.pending_action = "waiting_for_approval", {"tool": "write_file", "arguments": {}, "reason": "r"}
    loop.store.save_run(run)
    assert loop.resume_run(run.run_id, resume_loop=False, acknowledged_by="op").status == "waiting_for_approval"


def test_two_valid_tokens_execute_only_once(loop):
    run = loop.create_run("g", "t", tenant_id="t")
    run.status, run.pending_action = (
        "waiting_for_approval",
        {"tool": "write_file", "arguments": {"path": "a.txt", "content": "x"}, "reason": "r"},
    )
    loop.store.save_run(run)
    first = loop.generate_approval_token(run.run_id)
    second = loop.generate_approval_token(run.run_id)
    inner = loop.tools["write_file"]
    calls, refused = [], []

    class Racing(type(inner)):
        def execute(self, args, tenant_id="default_tenant"):
            calls.append(args)
            with pytest.raises(ValueError) as exc:  # second operator approves while the first is executing
                loop.approve_pending(run.run_id, approval_token=second, resume_loop=False)
            refused.append(str(exc.value))
            return ToolResult(success=True, output={}, tool_name="write_file")

    loop.tools["write_file"] = Racing(sandbox_root=loop.sandbox_root)
    loop.approve_pending(run.run_id, approval_token=first, resume_loop=False)
    assert len(calls) == 1 and len(refused) == 1


def test_failed_command_is_not_a_successful_action():
    res = AgentControlLoop._normalize_exec_result(
        ToolResult(success=True, output={"exit_code": 1, "failure_summary": "FAILED test_x"}, tool_name="run_tests")
    )
    assert (res.success, res.error) == (False, "FAILED test_x")


def test_agent_episodes_are_retrievable(engine):
    engine.episodic_memory.record_episode(
        session_id="s", goal="restart payments", action_taken="read_file", observed_outcome="ok",
        tenant_id="t", embedder=engine.memory_embedder,
    )
    vec = engine.memory_embedder.embed("restart payments")
    assert len(engine.episodic_memory.search_similar(tenant_id="t", query_vector=vec, min_sim=-1.0)) == 1


def test_gate_receives_model_risk(loop, monkeypatch):
    seen = []
    original = loop.policy_gate.evaluate
    monkeypatch.setattr(loop.policy_gate, "evaluate", lambda **k: (seen.append(k.get("authoritative_risk")), original(**k))[1])
    loop.step(loop.create_run("read status", "read status", tenant_id="t").run_id)
    assert any(r is not None for r in seen)


class _FakeNet:
    """Minimal stand-in whose decision head abstains while the candidate scorer is confident."""

    class config:
        class language_encoder:
            max_seq_length = 8

    def to(self, _):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        import torch
        one = torch.tensor([0.6])
        return {
            "decision": {
                "binary_prediction": torch.tensor([1]), "binary_confidence": one, "abstain": torch.tensor([True]),
                "decision_score": one, "priority_prediction": torch.tensor([1]),
            },
            "predictive": {
                "estimated_risk": one, "binary_outcome_logits": torch.tensor([[0.0]]), "numeric_outcome": torch.tensor([[1.0]]),
            },
            "candidates": {
                "abstained": torch.tensor([False]), "selected_candidate_idx": torch.tensor([0]),
                "choice_probabilities": torch.tensor([[0.97, 0.03]]),
            },
        }


def test_choice_task_preserves_network_abstention():
    import torch

    def tok(x, **k):
        n = len(x) if isinstance(x, list) else 1
        return {"input_ids": torch.ones((n, 8), dtype=torch.long), "attention_mask": torch.ones((n, 8), dtype=torch.long)}

    model = CognitiveDecisionModel(model=_FakeNet(), tokenizer=tok, device="cpu")
    choice = model.decide("unclear", task="choice", candidates=["a", "b"]).to_dict()
    assert choice["abstain"] is True and "uncertainty" in choice["abstention_reason"]
    # Tool ranking: advisory only, but never hidden
    ranking = model.decide("unclear", task="agent_control_step", candidates=["a", "b"]).to_dict()
    assert ranking["abstain"] is False and ranking["network_abstained"] is True


def test_contradictory_constraints_block_every_choice(engine):
    res = engine.process(
        text="Resolve the ticket", candidates=["auto_resolve", "escalate_to_tier2"],
        constraints=["prohibit auto_resolve", "must auto_resolve"], session_id="cc", tenant_id="t",
    )
    assert res.execution_authorized is False
    assert res.execution_status == "rejected"
