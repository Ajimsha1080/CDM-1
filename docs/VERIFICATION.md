# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 17:16:52 +0530
- **Git Commit**: `2334281`
- **Branch**: `feat/general-only`
- **OS Platform**: Windows-11-10.0.26300-SP0
- **Python Version**: Python 3.14.0
- **Docker verification**: not run on this host (tests marked `requires_docker` were deselected).

---

## 1. Test Suite (zero skips)

### Commands Executed
```bash
pytest -rs --strict-markers -m "not requires_docker" --junitxml=test-results.xml
python scripts/check_no_skips.py test-results.xml
```

### Verbatim Output (summary lines)
```text
754 passed, 6 deselected, 6 warnings in 268.84s (0:04:28)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 754 executed tests in test-results.xml.
```

---

## 2. In-Process End-to-End Verification Smoke Test

### Command Executed
```bash
CDM_ENV=development CDM_HMAC_SECRET=<throwaway local secret> python scripts/smoke_test.py
```

### Verbatim Output
```text
C:\Users\91730\AppData\Local\Programs\Python\Python314\Lib\site-packages\fastapi\testclient.py:1: StarletteDeprecationWarning: Using `httpx` with `starlette.testclient` is deprecated; install `httpx2` instead.
  from starlette.testclient import TestClient as TestClient  # noqa
2026-12-10 17:12:08,874 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 17:12:17,029 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 17:12:17,049 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 17:12:17,054 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 17:12:17,079 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 17:12:17,162 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 17:12:17,162 [INFO] [cdm.agent.loop] Run run_c43e11b5a5f14f1ea761758f6f15a4f8: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 17:12:17,249 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 17:12:17,249 [INFO] [cdm.agent.loop] Run run_c43e11b5a5f14f1ea761758f6f15a4f8: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 17:12:17,347 [WARNING] [cdm.agent.loop] Run run_c43e11b5a5f14f1ea761758f6f15a4f8: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 17:12:17,364 [WARNING] [cdm.agent.loop] Run run_c43e11b5a5f14f1ea761758f6f15a4f8: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 17:12:17,385 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=9ad4d62a1ddaf14d...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_d3d856a1bd4e498485957eda8d73733b
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_c43e11b5a5f14f1ea761758f6f15a4f8
    [+] Final Status:     waiting_for_approval
    [+] Steps Executed:   4
    [+] Accumulated Cost: $0.0006
    [+] Recorded Steps in Run History: 4
        - Step 1: Action='None' | Gate='allow' | Success=False
        - Step 2: Action='None' | Gate='allow' | Success=False
        - Step 3: Action='None' | Gate='blocked_loop' | Success=False
        - Step 4: Action='None' | Gate='suspend_systemic_failure' | Success=False

[Step 5] Cryptographic HMAC Provenance Verification on Audit Trail...
    [+] HMAC Signature Verification: PASSED (All step signatures verified)

[Step 6] Full Provenance Chain:
    --- Step 1 Provenance ---
        Execution ID:   run_c43e11b5a5f14f1ea761758f6f15a4f8_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   7c9d261bb8b0c7dea8e9c072424fd93c9feecffda2e6830d0ed7cd38e9d74250
        HMAC Signature: 0f3eaa97c825f1d8b89271f952b9cc536162311e6c695e902c4a280dc12a86b1
        Timestamp:      1796902937.2040393
    --- Step 2 Provenance ---
        Execution ID:   run_c43e11b5a5f14f1ea761758f6f15a4f8_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   eac48ea617b69409e988b231017ffd16509a22a40ffdd4bafb39810deaca05ee
        HMAC Signature: 52c8d9561d9a81e70d33e1f25fb47dd135e31a6a8ad38dc9a63637bac5cc7f63
        Timestamp:      1796902937.299175

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
