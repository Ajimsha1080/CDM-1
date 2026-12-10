"""Regression tests for Part 7: Hash-Chained Audit Trail & Tamper Detection."""

import os
import json
import tempfile
import subprocess
import sys

from cdm.execution.audit import AuditTrailManager
from cdm.inference.provenance import reload_runtime_secrets


def _create_three_step_audit(audit_dir: str, run_id: str = "run_chain_test") -> AuditTrailManager:
    mgr = AuditTrailManager(audit_dir=audit_dir)
    for step in (1, 2, 3):
        mgr.record_step(
            run_id=run_id,
            step_number=step,
            tenant_id="tenant_audit",
            proposed_action={"tool": "read_file", "arguments": {"path": f"f{step}.txt"}},
            gate_decision={"decision": "allow", "risk_score": 0.1},
            execution_result={"success": True, "output": f"ok_{step}"},
            verification_result={"verified": True},
        )
    return mgr


def test_valid_hash_chain_and_cli_passes():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = _create_three_step_audit(tmpdir)
        ok, issues = mgr.verify_run("run_chain_test")
        assert ok is True
        assert issues == []

        proc = subprocess.run(
            [sys.executable, "scripts/verify_audit.py", "--audit-dir", tmpdir, "--run-id", "run_chain_test"],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0
        assert "[PASS]" in proc.stdout


def test_modify_record_fails_verification():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = _create_three_step_audit(tmpdir)
        path = mgr._get_run_file("run_chain_test")
        lines = open(path, "r", encoding="utf-8").read().splitlines()
        rec2 = json.loads(lines[1])
        rec2["execution_result"]["output"] = "TAMPERED"
        lines[1] = json.dumps(rec2)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")

        ok, issues = mgr.verify_run("run_chain_test")
        assert ok is False
        assert any("hash mismatch" in i.lower() or "signature" in i.lower() for i in issues)


def test_delete_middle_record_fails_verification():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = _create_three_step_audit(tmpdir)
        path = mgr._get_run_file("run_chain_test")
        lines = open(path, "r", encoding="utf-8").read().splitlines()
        # Delete middle (index 1)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join([lines[0], lines[2]]) + "\n")

        ok, issues = mgr.verify_run("run_chain_test")
        assert ok is False
        assert any("sequence mismatch" in i.lower() or "hash chain broken" in i.lower() for i in issues)


def test_delete_last_record_fails_verification():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = _create_three_step_audit(tmpdir)
        path = mgr._get_run_file("run_chain_test")
        lines = open(path, "r", encoding="utf-8").read().splitlines()
        # Delete last (index 2)
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines[:2]) + "\n")

        ok, issues = mgr.verify_run("run_chain_test")
        assert ok is False
        assert any("truncation" in i.lower() or "head" in i.lower() for i in issues)


def test_reorder_records_fails_verification():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = _create_three_step_audit(tmpdir)
        path = mgr._get_run_file("run_chain_test")
        lines = open(path, "r", encoding="utf-8").read().splitlines()
        # Reorder 1, 3, 2
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join([lines[0], lines[2], lines[1]]) + "\n")

        ok, issues = mgr.verify_run("run_chain_test")
        assert ok is False
        assert any("sequence mismatch" in i.lower() for i in issues)


def test_key_id_rotation_verification(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("CDM_PROVENANCE_KEY_ID", "key-v1")
        monkeypatch.setenv("CDM_PROVENANCE_SECRET", "secret-v1-at-least-32-bytes-long-12345")
        reload_runtime_secrets()

        mgr = AuditTrailManager(audit_dir=tmpdir)
        r1 = mgr.record_step(
            run_id="run_rot",
            step_number=1,
            tenant_id="tenant_r",
            proposed_action={"tool": "read_file", "arguments": {"path": "a.txt"}},
            gate_decision={"decision": "allow", "risk_score": 0.1},
        )
        assert r1.key_id == "key-v1"

        # Rotate to key-v2 while keeping key-v1 in keyring
        monkeypatch.setenv("CDM_PROVENANCE_KEY_ID", "key-v2")
        monkeypatch.setenv("CDM_PROVENANCE_SECRET", "secret-v2-at-least-32-bytes-long-67890")
        monkeypatch.setenv("CDM_PROVENANCE_KEY_RING", json.dumps({"key-v1": "secret-v1-at-least-32-bytes-long-12345"}))
        reload_runtime_secrets()

        r2 = mgr.record_step(
            run_id="run_rot",
            step_number=2,
            tenant_id="tenant_r",
            proposed_action={"tool": "read_file", "arguments": {"path": "b.txt"}},
            gate_decision={"decision": "allow", "risk_score": 0.1},
        )
        assert r2.key_id == "key-v2"

        ok, issues = mgr.verify_run("run_rot")
        assert ok is True, f"Expected rotated chain to verify, got: {issues}"


def _step(mgr, run_id, step):
    return mgr.record_step(
        run_id=run_id, step_number=step, tenant_id="tenant_audit",
        proposed_action={"tool": "read_file", "arguments": {"path": f"f{step}.txt"}},
        gate_decision={"decision": "allow", "risk_score": 0.1},
        execution_result={"success": True, "output": f"ok_{step}"},
    )


def test_a_failed_audit_write_leaves_the_signed_trail_verifiable(tmp_path, monkeypatch):
    import pytest

    mgr = AuditTrailManager(audit_dir=str(tmp_path))
    _step(mgr, "run_ok", 1)

    # The run's file cannot be written, after its index entry was appended (a full disk, a permission problem)
    real_run_file = mgr._get_run_file
    monkeypatch.setattr(mgr, "_get_run_file", lambda run_id: str(tmp_path) if run_id == "run_fails" else real_run_file(run_id))
    with pytest.raises(OSError):
        _step(mgr, "run_fails", 1)
    monkeypatch.setattr(mgr, "_get_run_file", real_run_file)
    assert mgr.verify_run_index()[0] is True and mgr.verify_all_runs()[0] is True

    # Both files written, then the database refuses the commit's last statement
    real_conn = mgr._get_head_conn

    class Refusing:
        def __init__(self, conn):
            self.conn = conn

        def execute(self, sql, *args):
            if "INSERT INTO audit_run_heads" in sql:
                raise OSError("disk I/O error")
            return self.conn.execute(sql, *args)

        def __getattr__(self, name):
            return getattr(self.conn, name)

    monkeypatch.setattr(mgr, "_get_head_conn", lambda: Refusing(real_conn()))
    with pytest.raises(OSError):
        _step(mgr, "run_fails", 1)
    monkeypatch.setattr(mgr, "_get_head_conn", real_conn)
    assert mgr.verify_run_index()[0] is True and mgr.verify_all_runs()[0] is True

    # Once the problem is gone, the same run is recorded normally and everything still verifies
    _step(mgr, "run_fails", 1)
    _step(mgr, "run_fails", 2)
    assert mgr.verify_run_index()[0] is True and mgr.verify_all_runs()[0] is True
