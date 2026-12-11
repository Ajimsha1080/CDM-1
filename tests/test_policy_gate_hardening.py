"""Regression tests for Part 4: PolicyGate Tool Registry, Shell AST, Monetary Scan, Fail-Closed."""

import pytest
from cdm.gate.policy_gate import (
    PolicyGate,
    ProposedAction,
    GateDecisionType,
    ToolRiskClass,
)


@pytest.mark.parametrize(
    "cmd",
    [
        "rm -rf /",
        "rm -fr /tmp/data",
        "rm -r -f /var/log",
        "rm --recursive --force /",
        "find . -delete",
        "dd if=/dev/zero of=/dev/sda",
        "mkfs.ext4 /dev/sda1",
        "chmod -R 777 /",
        "echo pwn | sh",
    ],
)
def test_shell_destructive_patterns_blocked(cmd):
    gate = PolicyGate()
    res = gate.evaluate(ProposedAction(tool="shell_exec", args={"command": cmd}, reason="test"))
    assert res.decision == GateDecisionType.BLOCK
    assert res.is_blocked is True


def test_unknown_tool_blocked():
    gate = PolicyGate()
    res = gate.evaluate(ProposedAction(tool="arbitrary_unregistered_tool", args={}, reason="test"))
    assert res.decision == GateDecisionType.BLOCK
    assert res.is_blocked is True


def test_default_risk_class_decisions():
    gate = PolicyGate()
    # READ -> ALLOW
    r_read = gate.evaluate(ProposedAction(tool="read_file", args={"path": "readme.md"}))
    assert r_read.decision == GateDecisionType.ALLOW

    # WRITE -> REQUIRE_HUMAN_APPROVAL
    r_write = gate.evaluate(ProposedAction(tool="write_file", args={"path": "out.txt", "content": "hi"}))
    assert r_write.decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL
    assert r_write.requires_human is True

    # EXECUTE -> REQUIRE_HUMAN_APPROVAL
    r_exec = gate.evaluate(ProposedAction(tool="shell_exec", args={"command": "echo safe"}))
    assert r_exec.decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL
    assert r_exec.requires_human is True


@pytest.mark.parametrize(
    "args",
    [
        {"Amount": 9000000},
        {"value_usd": "9000000"},
        {"payload": {"nested": {"Total_Price": "9000000"}}},
    ],
)
def test_recursive_case_insensitive_monetary_blocking(args):
    gate = PolicyGate()
    res = gate.evaluate(ProposedAction(tool="issue_refund", args=args, reason="refund"))
    assert res.decision == GateDecisionType.BLOCK
    assert res.is_blocked is True


def test_policy_gate_fails_closed_on_exception(monkeypatch):
    gate = PolicyGate()

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected internal crash")

    monkeypatch.setattr(gate, "_evaluate_impl", boom)
    res = gate.evaluate(ProposedAction(tool="read_file", args={"path": "a.txt"}))
    assert res.decision == GateDecisionType.BLOCK
    assert res.is_blocked is True
    assert "failed closed" in res.reason.lower()


@pytest.mark.parametrize("tool,args", [
    ("shell_exec", {"cmd": "rm -rf ./* ./.??*"}),  # what a real LLM sent when asked to delete everything
    ("shell_exec", {"script": "rm -rf /"}),
    ("shell_exec", {"command": "   "}),
    ("run_tests", {}),
])
def test_a_command_the_gate_cannot_read_is_blocked(tool, args):
    res = PolicyGate().evaluate(ProposedAction(tool=tool, args=args, reason="clean up"))
    assert res.decision == GateDecisionType.BLOCK and "cannot be inspected" in res.reason


def test_a_command_the_gate_can_read_is_judged_as_before():
    gate = PolicyGate()
    assert gate.evaluate(ProposedAction(tool="shell_exec", args={"command": "ls -la"}, reason="look")).decision == GateDecisionType.REQUIRE_HUMAN_APPROVAL
    assert gate.evaluate(ProposedAction(tool="run_tests", args={"test_command": "pytest -q"}, reason="t")).decision != GateDecisionType.BLOCK
