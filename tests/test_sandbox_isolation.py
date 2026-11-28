"""Regression tests for Part 2: Per-Tenant Sandbox Isolation & Path Jail."""

import os
import tempfile
import pytest

from cdm.execution.tools.file_tool import (
    FileReadTool,
    FileWriteTool,
    validate_sandbox_root,
    get_tenant_sandbox_dir,
)
from cdm.execution.tools.engineering_tools import EnhancedFileReadTool
from cdm.execution.verifier import OutcomeVerifier, VerificationSpec
from cdm.execution.audit import AuditTrailManager
from cdm.agent.loop import AgentControlLoop


def test_agent_loop_never_defaults_to_cwd(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("CDM_DATA_DIR", tmpdir)
        monkeypatch.delenv("CDM_SANDBOX_ROOT", raising=False)
        loop = AgentControlLoop()
        assert os.path.realpath(loop.sandbox_root) != os.path.realpath(os.getcwd())
        assert os.path.realpath(loop.sandbox_root) == os.path.realpath(os.path.join(tmpdir, "sandboxes"))
        assert loop.isolate_tenants is True


def test_validate_sandbox_root_refuses_overlap():
    with tempfile.TemporaryDirectory() as tmpdir:
        app_dir = os.path.join(tmpdir, "app")
        os.makedirs(os.path.join(app_dir, "api"), exist_ok=True)
        key_db = os.path.join(tmpdir, "data", "api_keys.sqlite")
        os.makedirs(os.path.dirname(key_db), exist_ok=True)
        with open(key_db, "w") as f:
            f.write("db")

        # Overlaps app_dir itself
        with pytest.raises(RuntimeError, match="overlaps application directory"):
            validate_sandbox_root(app_dir, app_dir=app_dir, forbidden_files=[key_db])

        # Overlaps api/ subdirectory
        with pytest.raises(RuntimeError, match="overlaps application directory"):
            validate_sandbox_root(os.path.join(app_dir, "api"), app_dir=app_dir, forbidden_files=[key_db])

        # Overlaps key/database files
        with pytest.raises(RuntimeError, match="overlaps sensitive file"):
            validate_sandbox_root(os.path.join(tmpdir, "data"), app_dir=app_dir, forbidden_files=[key_db])

        # Valid isolated sandbox passes
        validate_sandbox_root(os.path.join(tmpdir, "data", "sandboxes"), app_dir=app_dir, forbidden_files=[key_db])


def test_per_tenant_sandbox_isolation_and_traversal_blocked():
    with tempfile.TemporaryDirectory() as tmpdir:
        sandbox_root = os.path.join(tmpdir, "sandboxes")
        outside_secret = os.path.join(tmpdir, "api_keys.sqlite")
        with open(outside_secret, "w") as f:
            f.write("SUPER_SECRET_HASH")

        writer = FileWriteTool(sandbox_root=sandbox_root, isolate_tenants=True)
        reader = FileReadTool(sandbox_root=sandbox_root, isolate_tenants=True)
        eng_reader = EnhancedFileReadTool(sandbox_root=sandbox_root, isolate_tenants=True)

        # Tenant A writes a file
        res_w = writer.execute({"path": "secret_a.txt", "content": "tenant_a_only"}, tenant_id="tenant_A")
        assert res_w.success is True

        # Tenant A can read its own file
        res_ra = reader.execute({"path": "secret_a.txt"}, tenant_id="tenant_A")
        assert res_ra.success is True
        assert res_ra.output["content"] == "tenant_a_only"

        # Tenant B cannot read Tenant A's file (even via ../)
        res_rb1 = reader.execute({"path": "secret_a.txt"}, tenant_id="tenant_B")
        assert res_rb1.success is False
        res_rb2 = reader.execute({"path": "../tenant_A/secret_a.txt"}, tenant_id="tenant_B")
        assert res_rb2.success is False
        assert "Access denied" in (res_rb2.error or "")

        # Cannot read outside secret via ../ or absolute path
        res_trav = eng_reader.execute({"path": "../../api_keys.sqlite"}, tenant_id="tenant_A")
        assert res_trav.success is False
        res_abs = eng_reader.execute({"path": outside_secret}, tenant_id="tenant_A")
        assert res_abs.success is False


def test_symlink_escape_blocked_in_tools_and_verifier():
    with tempfile.TemporaryDirectory() as tmpdir:
        sandbox_root = os.path.join(tmpdir, "sandboxes")
        outside_file = os.path.join(tmpdir, "host_secret.txt")
        with open(outside_file, "w") as f:
            f.write("HOST_SECRET_TOKEN")

        tenant_dir = get_tenant_sandbox_dir(sandbox_root, "tenant_sym")
        link_path = os.path.join(tenant_dir, "escape_link.txt")
        try:
            os.symlink(outside_file, link_path)
        except OSError:
            pytest.skip("Symlink creation requires elevated privileges on this Windows host")

        reader = FileReadTool(sandbox_root=sandbox_root, isolate_tenants=True)
        res = reader.execute({"path": "escape_link.txt"}, tenant_id="tenant_sym")
        assert res.success is False
        assert "Access denied" in (res.error or "")

        v_exists = OutcomeVerifier.verify(
            VerificationSpec(check_type="file_exists", target="escape_link.txt"),
            sandbox_root=sandbox_root,
            tenant_id="tenant_sym",
        )
        assert v_exists.verified is False

        v_contains = OutcomeVerifier.verify(
            VerificationSpec(check_type="file_contains", target="escape_link.txt", expected_value="HOST_SECRET_TOKEN"),
            sandbox_root=sandbox_root,
            tenant_id="tenant_sym",
        )
        assert v_contains.verified is False


def test_verifier_cannot_read_outside_sandbox():
    with tempfile.TemporaryDirectory() as tmpdir:
        sandbox_root = os.path.join(tmpdir, "sandboxes")
        outside_file = os.path.join(tmpdir, "outside.txt")
        with open(outside_file, "w") as f:
            f.write("OUTSIDE_DATA")

        for target in ["../outside.txt", outside_file]:
            v = OutcomeVerifier.verify(
                VerificationSpec(check_type="file_contains", target=target, expected_value="OUTSIDE_DATA"),
                sandbox_root=sandbox_root,
                tenant_id="tenant_v",
            )
            assert v.verified is False
            assert "Security violation" in (v.failure_reason or "")


def test_audit_dir_respects_cdm_data_dir(monkeypatch):
    with tempfile.TemporaryDirectory() as tmpdir:
        monkeypatch.setenv("CDM_DATA_DIR", tmpdir)
        audit = AuditTrailManager()
        assert os.path.realpath(audit.audit_dir) == os.path.realpath(os.path.join(tmpdir, "agent_runs"))
