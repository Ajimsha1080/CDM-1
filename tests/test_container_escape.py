"""Regression tests for Part 3: Container Escape Prevention & Hardened Docker Execution."""

import os
import subprocess
import tempfile
import pytest

from cdm.execution.tools.engineering_tools import RunTestsTool
from cdm.execution.tools.shell_tool import SandboxedShellTool


def test_run_tests_rejects_container_id_argument():
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(TypeError):
            RunTestsTool(sandbox_root=tmpdir, container_id="host_container_123")

        tool = RunTestsTool(sandbox_root=tmpdir, enabled=True)
        res = tool.execute({"test_command": "pytest", "container_id": "host_container_123"})
        assert res.success is False
        assert "container_id" in (res.error or "").lower()


def test_run_tests_disabled_when_flag_off(monkeypatch):
    monkeypatch.setenv("CDM_SHELL_TOOL_ENABLED", "false")
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = RunTestsTool(sandbox_root=tmpdir)
        monkeypatch.setattr(tool, "is_docker_available", lambda: True)
        res = tool.execute({"test_command": "pytest"})
        assert res.success is False
        assert "disabled" in (res.error or "").lower()


def test_run_tests_hardened_docker_flags_and_no_exec(monkeypatch):
    monkeypatch.setenv("CDM_SHELL_TOOL_ENABLED", "true")
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = RunTestsTool(sandbox_root=tmpdir, isolate_tenants=True)
        monkeypatch.setattr(tool, "is_docker_available", lambda: True)

        captured = {}

        def mock_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["shell"] = kwargs.get("shell")

            class Proc:
                returncode = 0
                stdout = "1 passed"
                stderr = ""
            return Proc()

        monkeypatch.setattr("subprocess.run", mock_run)
        res = tool.execute({"test_command": "pytest -q"}, tenant_id="tenant_xyz")
        assert res.success is True
        cmd = captured["cmd"]
        assert captured["shell"] is False
        assert cmd[0:2] == ["docker", "run"]
        assert "exec" not in cmd
        assert "--network" in cmd and "none" in cmd
        assert "--read-only" in cmd
        assert "--user" in cmd and "65534:65534" in cmd
        assert "--cap-drop" in cmd and "ALL" in cmd
        assert "--security-opt" in cmd and "no-new-privileges" in cmd
        assert "--pids-limit=128" in cmd
        assert "--memory" in cmd and "512m" in cmd
        assert "--cpus=1" in cmd
        assert "--tmpfs" in cmd
        assert "--name" in cmd
        assert any("@sha256:" in a for a in cmd)
        # Mounted path must be only the tenant sandbox
        assert any("tenant_xyz" in a for a in cmd if ":/workspace" in a)


def test_run_tests_and_shell_cleanup_on_timeout(monkeypatch):
    monkeypatch.setenv("CDM_SHELL_TOOL_ENABLED", "true")
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = RunTestsTool(sandbox_root=tmpdir)
        monkeypatch.setattr(tool, "is_docker_available", lambda: True)

        calls = []

        def mock_run(cmd, **kwargs):
            calls.append(cmd)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=1.0)
            class Proc:
                returncode = 0
                stdout = ""
                stderr = ""
            return Proc()

        monkeypatch.setattr("subprocess.run", mock_run)
        res = tool.execute({"test_command": "sleep 999"})
        assert res.success is True
        assert res.output["timed_out"] is True
        assert len(calls) == 2
        assert calls[1][0:3] == ["docker", "rm", "-f"]


def test_shell_tool_hardened_defaults(monkeypatch):
    monkeypatch.setenv("CDM_SHELL_TOOL_ENABLED", "true")
    with tempfile.TemporaryDirectory() as tmpdir:
        tool = SandboxedShellTool(working_dir=tmpdir, isolate_tenants=True)
        monkeypatch.setattr(tool, "is_docker_available", lambda: True)

        captured = {}

        def mock_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["shell"] = kwargs.get("shell")
            class Proc:
                returncode = 0
                stdout = "ok"
                stderr = ""
            return Proc()

        monkeypatch.setattr("subprocess.run", mock_run)
        res = tool.execute({"command": "ls"}, tenant_id="tenant_sh")
        assert res.success is True
        cmd = captured["cmd"]
        assert captured["shell"] is False
        assert "--user" in cmd and "65534:65534" in cmd
        assert "--memory" in cmd and "512m" in cmd
        assert "--cpus=1" in cmd
        assert "--pids-limit=128" in cmd
        assert any("tenant_sh" in a for a in cmd if ":/workspace" in a)
