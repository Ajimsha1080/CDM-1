# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 19:39:45 +0530
- **Git Commit**: `cf0228b`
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
764 passed, 6 deselected, 6 warnings in 309.87s (0:05:09)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 764 executed tests in test-results.xml.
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
2026-12-10 19:39:34,532 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 19:39:43,917 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 19:39:43,937 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 19:39:43,943 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 19:39:43,974 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 19:39:44,061 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 19:39:44,061 [INFO] [cdm.agent.loop] Run run_6f4379c544324390b9c66bc6171684ca: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 19:39:44,154 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 19:39:44,154 [INFO] [cdm.agent.loop] Run run_6f4379c544324390b9c66bc6171684ca: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 19:39:44,245 [WARNING] [cdm.agent.loop] Run run_6f4379c544324390b9c66bc6171684ca: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 19:39:44,262 [WARNING] [cdm.agent.loop] Run run_6f4379c544324390b9c66bc6171684ca: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 19:39:44,282 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=83864bb576a7c645...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_5742b8f0a6294cd8adc9603b25162e90
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_6f4379c544324390b9c66bc6171684ca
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
        Execution ID:   run_6f4379c544324390b9c66bc6171684ca_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   6524157b49f5e9db0e7e2560de8349f3226228e1de36a09330c0e416b8d81bcb
        HMAC Signature: cea6c2bdacc53a700a05a93feb78ba315a7ed52e3b6fa3e2c0a6e716fa9587fd
        Timestamp:      1796911784.10593
    --- Step 2 Provenance ---
        Execution ID:   run_6f4379c544324390b9c66bc6171684ca_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   f4da5e9c3a43e1f8a7182f0f6cf544462896da409cf34b6fe0063f5f736c03a8
        HMAC Signature: 9aba55d8f4eed3a2ab46f0ca275213a76fc1adcfd5a1deb6d81964cccb73f116
        Timestamp:      1796911784.204038

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
