"""Tests for Cryptographically Verifiable, Expiring, Action-Bound Approvals in CDM-1."""

import os
import time
import tempfile
import logging
import pytest
from fastapi.testclient import TestClient
from cdm.security.approval import (
    generate_action_approval,
    verify_action_approval,
    ActionApproval,
    get_hmac_secret,
)
from cdm.agent.loop import AgentControlLoop, AgentStore, AgentRunState
from cdm.llm import MockLLMProvider
from api.auth import PersistentApiKeyManager
from api.main import app, KEY_MANAGER


@pytest.fixture(autouse=True)
def _set_test_hmac_secret(monkeypatch):
    monkeypatch.setenv("CDM_HMAC_SECRET", "test-hmac-secret-at-least-32-bytes-long-12345")


def test_action_approval_token_generation_and_verification():
    """Verify standard approval generation and successful HMAC validation."""
    token_str = generate_action_approval(
        tenant_id="tenant_finance",
        user_id="operator_sarah",
        plan_id="run_wire_001",
        action_name="issue_wire_transfer",
        ttl_seconds=300.0,
    )
    assert isinstance(token_str, str)
    assert len(token_str) > 30

    valid, err, app_obj = verify_action_approval(
        token_str=token_str,
        expected_tenant_id="tenant_finance",
        expected_plan_id="run_wire_001",
        expected_action_name="issue_wire_transfer",
    )
    assert valid is True
    assert err is None
    assert app_obj is not None
    assert app_obj.user_id == "operator_sarah"
    assert app_obj.action_name == "issue_wire_transfer"


def test_action_approval_rejection_on_expiration():
    """Verify expired token is rejected with explicit expiration error."""
    expired_token = generate_action_approval(
        tenant_id="tenant_ops",
        user_id="operator_mike",
        plan_id="run_restart_002",
        action_name="reboot_node",
        ttl_seconds=-5.0,  # Already expired
    )
    valid, err, app_obj = verify_action_approval(
        token_str=expired_token,
        expected_tenant_id="tenant_ops",
        expected_plan_id="run_restart_002",
        expected_action_name="reboot_node",
    )
    assert valid is False
    assert "Approval token expired" in (err or "")


def test_action_approval_rejection_on_action_mismatch():
    """Verify token bound to Action A cannot be reused or replayed for Action B."""
    token_action_a = generate_action_approval(
        tenant_id="tenant_ops",
        user_id="operator_mike",
        plan_id="run_003",
        action_name="read_telemetry",
        ttl_seconds=300.0,
    )
    valid, err, app_obj = verify_action_approval(
        token_str=token_action_a,
        expected_tenant_id="tenant_ops",
        expected_plan_id="run_003",
        expected_action_name="delete_database",  # Mismatched action
    )
    assert valid is False
    assert "Action mismatch" in (err or "")


def test_action_approval_rejection_on_tenant_mismatch():
    """Verify token from Tenant A cannot approve an action for Tenant B."""
    token_tenant_a = generate_action_approval(
        tenant_id="tenant_alpha",
        user_id="operator_1",
        plan_id="run_004",
        action_name="restart_service",
        ttl_seconds=300.0,
    )
    valid, err, app_obj = verify_action_approval(
        token_str=token_tenant_a,
        expected_tenant_id="tenant_beta",  # Different tenant
        expected_plan_id="run_004",
        expected_action_name="restart_service",
    )
    assert valid is False
    assert "Tenant mismatch" in (err or "")


def test_action_approval_rejection_on_signature_tampering():
    """Verify cryptographic HMAC tampering detection."""
    token_str = generate_action_approval(
        tenant_id="tenant_ops",
        user_id="operator_1",
        plan_id="run_005",
        action_name="execute_migration",
        ttl_seconds=300.0,
    )
    token_obj = ActionApproval.deserialize(token_str)
    # Tamper with signature
    token_obj.signature = "0" * len(token_obj.signature)
    tampered_str = token_obj.serialize()

    valid, err, app_obj = verify_action_approval(
        token_str=tampered_str,
        expected_tenant_id="tenant_ops",
        expected_plan_id="run_005",
        expected_action_name="execute_migration",
    )
    assert valid is False
    assert "forgery detected" in (err or "").lower() or "mismatch" in (err or "").lower()


def test_hmac_secret_enforcement_prod_vs_dev(monkeypatch, caplog):
    """Production refuses unset/short CDM_HMAC_SECRET; dev generates random secret with warning."""
    import cdm.security.approval as app_mod

    monkeypatch.delenv("CDM_HMAC_SECRET", raising=False)
    monkeypatch.setenv("CDM_ENV", "production")
    with pytest.raises(RuntimeError, match="CDM_HMAC_SECRET"):
        get_hmac_secret()

    monkeypatch.setenv("CDM_HMAC_SECRET", "short")
    with pytest.raises(RuntimeError, match="CDM_HMAC_SECRET"):
        get_hmac_secret()

    monkeypatch.delenv("CDM_HMAC_SECRET", raising=False)
    monkeypatch.setenv("CDM_ENV", "development")
    app_mod._DEV_EPHEMERAL_HMAC_SECRET = None
    with caplog.at_level(logging.WARNING):
        dev_secret = get_hmac_secret()
    assert len(dev_secret) >= 32
    assert "ephemeral random HMAC secret" in caplog.text


def test_approve_pending_security_rejections_and_single_use():
    """Verify no token, forged, wrong run/tool/args, and replay are all rejected; valid token executes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = AgentStore(db_path=os.path.join(tmpdir, "runs.sqlite"))
        canned = (
            '{"tool": "shell_exec", "arguments": {"command": "echo ok", "amount": 1200.0}, '
            '"reason": "High value", "claim_goal_met": false}'
        )
        loop = AgentControlLoop(
            llm_provider=MockLLMProvider(response_canned=canned),
            store=store,
            sandbox_root=tmpdir,
        )
        run1 = loop.create_run(goal="Test 1", task_description="Test 1", tenant_id="tenant_sec")
        run2 = loop.create_run(goal="Test 2", task_description="Test 2", tenant_id="tenant_sec")
        loop.step(run1.run_id)
        loop.step(run2.run_id)

        # 1. Missing token -> rejected
        with pytest.raises(ValueError, match="required"):
            loop.approve_pending(run1.run_id, approval_token=None, resume_loop=False)

        # 2. Forged token -> rejected
        valid_tok = loop.generate_approval_token(run1.run_id, operator_id="op_1", ttl_seconds=120.0)
        tok_obj = ActionApproval.deserialize(valid_tok)
        tok_obj.signature = "f" * len(tok_obj.signature)
        with pytest.raises(ValueError, match="verification failed"):
            loop.approve_pending(run1.run_id, approval_token=tok_obj.serialize(), resume_loop=False)

        # 3. Wrong run_id -> rejected
        with pytest.raises(ValueError, match="Plan mismatch"):
            loop.approve_pending(run2.run_id, approval_token=valid_tok, resume_loop=False)

        # 4. Wrong tool -> rejected
        wrong_tool_tok = generate_action_approval(
            tenant_id="tenant_sec",
            user_id="op_1",
            plan_id=run1.run_id,
            action_name="write_file",
            arguments={"command": "echo ok", "amount": 1200.0},
        )
        with pytest.raises(ValueError, match="Action mismatch"):
            loop.approve_pending(run1.run_id, approval_token=wrong_tool_tok, resume_loop=False)

        # 5. Wrong arguments -> rejected
        wrong_args_tok = generate_action_approval(
            tenant_id="tenant_sec",
            user_id="op_1",
            plan_id=run1.run_id,
            action_name="shell_exec",
            arguments={"command": "echo hacked", "amount": 1200.0},
        )
        with pytest.raises(ValueError, match="Arguments mismatch"):
            loop.approve_pending(run1.run_id, approval_token=wrong_args_tok, resume_loop=False)

        # 6. TTL bounds enforced
        with pytest.raises(ValueError, match="ttl_seconds"):
            loop.generate_approval_token(run1.run_id, ttl_seconds=0.5)
        with pytest.raises(ValueError, match="ttl_seconds"):
            loop.generate_approval_token(run1.run_id, ttl_seconds=3601.0)

        # 7. Valid token executes once
        res = loop.approve_pending(run1.run_id, approval_token=valid_tok, resume_loop=False)
        assert res.history[0]["gate_decision"] == "human_approved"

        # 8. Replay same token on another waiting run (or re-paused state) -> rejected
        r1_loaded = store.load_run(run1.run_id)
        r1_loaded.status = "waiting_for_approval"
        r1_loaded.pending_action = {"tool": "shell_exec", "arguments": {"command": "echo ok", "amount": 1200.0}, "reason": "High value", "claim_goal_met": False}
        store.save_run(r1_loaded)
        with pytest.raises(ValueError, match="replay detected"):
            loop.approve_pending(run1.run_id, approval_token=valid_tok, resume_loop=False)


def test_api_role_enforcement_for_approvals():
    """Only 'approver' role keys may mint approval tokens or call /approve; 'agent' keys get 403."""
    agent_key = "cdm_test_agent_role_key_12345"
    approver_key = "cdm_test_approver_role_key_67890"
    KEY_MANAGER.register_key(agent_key, "tenant_role_test", tier="enterprise", rate_limit_rpm=500, role="agent")
    KEY_MANAGER.register_key(approver_key, "tenant_role_test", tier="enterprise", rate_limit_rpm=500, role="approver")

    with TestClient(app) as client:
        # Create a run that pauses for approval (or create and manually set waiting_for_approval in store)
        r_create = client.post(
            "/v1/agent/runs",
            json={"goal": "High value transfer", "task_description": "Transfer $1200", "auto_run": False},
            headers={"Authorization": f"Bearer {agent_key}"},
        )
        assert r_create.status_code == 200
        run_id = r_create.json()["run_id"]

        # Put run into waiting_for_approval via store
        from api.main import runtime_agent_loop
        run_obj = runtime_agent_loop.store.load_run(run_id)
        run_obj.status = "waiting_for_approval"
        run_obj.pending_action = {"tool": "write_file", "arguments": {"path": "ok.txt", "content": "hi"}, "reason": "Test", "claim_goal_met": False}
        runtime_agent_loop.store.save_run(run_obj)

        # Agent key cannot mint token -> 403
        r_mint_agent = client.post(
            f"/v1/agent/runs/{run_id}/approval-token",
            headers={"Authorization": f"Bearer {agent_key}"},
        )
        assert r_mint_agent.status_code == 403

        # Approver key can mint token -> 200
        r_mint_approver = client.post(
            f"/v1/agent/runs/{run_id}/approval-token",
            headers={"Authorization": f"Bearer {approver_key}"},
        )
        assert r_mint_approver.status_code == 200
        tok = r_mint_approver.json()["approval_token"]

        # Agent key cannot call /approve even with valid token -> 403
        r_app_agent = client.post(
            f"/v1/agent/runs/{run_id}/approve",
            json={"operator_id": "op_agent", "approval_token": tok},
            headers={"Authorization": f"Bearer {agent_key}"},
        )
        assert r_app_agent.status_code == 403

        # Approver key without token -> 400
        r_app_no_tok = client.post(
            f"/v1/agent/runs/{run_id}/approve",
            json={"operator_id": "op_approver"},
            headers={"Authorization": f"Bearer {approver_key}"},
        )
        assert r_app_no_tok.status_code == 400

        # Approver key with valid token -> 200
        r_app_ok = client.post(
            f"/v1/agent/runs/{run_id}/approve",
            json={"operator_id": "op_approver", "approval_token": tok},
            headers={"Authorization": f"Bearer {approver_key}"},
        )
        assert r_app_ok.status_code == 200
