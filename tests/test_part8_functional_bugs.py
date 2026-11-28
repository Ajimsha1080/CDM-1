"""Regression tests for Part 8: LFS/Undersized Fallback, MockLLMProvider, train_multitask import, check_no_skips, async chat."""

import os
import json
import tempfile
import pytest
from fastapi.testclient import TestClient

from cdm.inference.pipeline import CognitiveDecisionModel
from cdm.llm.local_provider import MockLLMProvider
from cdm.agent.loop import AgentControlLoop, AgentStore
from scripts.check_no_skips import check_no_skips
from api.main import app, KEY_MANAGER


def test_lfs_pointer_and_undersized_weights_handling():
    with tempfile.TemporaryDirectory() as tmpdir:
        weights_path = os.path.join(tmpdir, "model.safetensors")
        # 1. Git LFS pointer file
        with open(weights_path, "wb") as f:
            f.write(b"version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 633465536\n")

        # Production -> clear error
        with pytest.raises(ValueError, match="Git LFS pointer"):
            CognitiveDecisionModel.from_pretrained(tmpdir, allow_fallback=False)

        # Development -> rule fallback with calibrated=False and mode="rule_fallback"
        fb = CognitiveDecisionModel.from_pretrained(tmpdir, allow_fallback=True)
        assert fb.is_fallback is True
        res = fb.decide(text="Assess refund risk", task="binary")
        assert res.calibrated is False
        assert res.mode == "rule_fallback"
        assert res.to_dict()["calibrated"] is False
        assert res.to_dict()["mode"] == "rule_fallback"

        # 2. Undersized file
        with open(weights_path, "wb") as f:
            f.write(b"tiny")
        with pytest.raises(ValueError, match="undersized"):
            CognitiveDecisionModel.from_pretrained(tmpdir, allow_fallback=False)


def test_mock_llm_provider_compatible_with_agent_loop():
    from cdm.llm.base import LLMMessage
    with tempfile.TemporaryDirectory() as tmpdir:
        store = AgentStore(db_path=os.path.join(tmpdir, "runs.sqlite"))
        llm = MockLLMProvider()
        resp = llm.complete([LLMMessage(role="user", content="check status")])
        parsed = json.loads(resp.raw_text)
        assert "tool" in parsed and "reason" in parsed

        loop = AgentControlLoop(llm_provider=llm, store=store, sandbox_root=tmpdir)
        # Seed status.txt so read_file succeeds
        with open(os.path.join(tmpdir, "status.txt"), "w") as f:
            f.write("OK")

        run = loop.create_run(goal="Check status", task_description="Read status.txt", tenant_id="t_mock")
        stepped = loop.step(run.run_id)
        assert stepped.step_count == 1
        assert stepped.history[0]["tool"] == "read_file"
        assert stepped.history[0]["success"] is True


def test_train_multitask_imports_cleanly():
    import importlib
    mod = importlib.import_module("research.training.train_multitask")
    assert hasattr(mod, "cache_multitask_examples")


def test_check_no_skips_fails_on_error_failure_and_skip():
    with tempfile.TemporaryDirectory() as tmpdir:
        # 1. Skip -> fail
        p_skip = os.path.join(tmpdir, "skip.xml")
        with open(p_skip, "w") as f:
            f.write('<testsuite tests="1" errors="0" failures="0"><testcase classname="t" name="a"><skipped message="s"/></testcase></testsuite>')
        assert check_no_skips(p_skip) == 1

        # 2. Failure -> fail
        p_fail = os.path.join(tmpdir, "fail.xml")
        with open(p_fail, "w") as f:
            f.write('<testsuite tests="1" errors="0" failures="1"><testcase classname="t" name="a"><failure message="f"/></testcase></testsuite>')
        assert check_no_skips(p_fail) == 1

        # 3. Collection error -> fail
        p_err = os.path.join(tmpdir, "err.xml")
        with open(p_err, "w") as f:
            f.write('<testsuite tests="0" errors="1" failures="0"><testcase classname="t" name="collect"><error message="e"/></testcase></testsuite>')
        assert check_no_skips(p_err) == 1

        # 4. Clean -> pass
        p_ok = os.path.join(tmpdir, "ok.xml")
        with open(p_ok, "w") as f:
            f.write('<testsuite tests="1" errors="0" failures="0"><testcase classname="t" name="a"/></testsuite>')
        assert check_no_skips(p_ok) == 0


def test_async_chat_endpoints():
    key = "cdm_chat_async_key_123"
    KEY_MANAGER.register_key(key, "tenant_chat_async", tier="enterprise", rate_limit_rpm=500)
    headers = {"Authorization": f"Bearer {key}"}
    with TestClient(app) as client:
        r1 = client.post(
            "/v1/chat/completions",
            json={"model": "cdm-1", "messages": [{"role": "user", "content": "Check node status"}]},
            headers=headers,
        )
        assert r1.status_code == 200
        assert "choices" in r1.json()

        r2 = client.post(
            "/v1/messages",
            json={"model": "cdm-1", "messages": [{"role": "user", "content": "Check node status"}]},
            headers=headers,
        )
        assert r2.status_code == 200
        assert "content" in r2.json()
