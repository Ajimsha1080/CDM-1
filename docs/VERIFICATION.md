# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-11 23:45:55 +0530
- **Git Commit**: `147f28e`
- **Branch**: `feat/general-only`
- **OS Platform**: Windows-11-10.0.26300-SP0
- **Python Version**: Python 3.14.0
- **Docker verification**: run on this host (section 3)

---

## 1. Test Suite (zero skips)

### Commands Executed
```bash
pytest -rs --strict-markers -m "not requires_docker" --junitxml=test-results.xml
python scripts/check_no_skips.py test-results.xml
```

### Verbatim Output (summary lines)
```text
810 passed, 7 deselected, 6 warnings in 897.06s (0:14:57)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 810 executed tests in test-results.xml.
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
2026-12-11 23:45:33,177 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-11 23:45:52,387 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-11 23:45:52,424 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-11 23:45:52,435 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-11 23:45:52,500 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-11 23:45:52,705 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 23:45:52,705 [INFO] [cdm.agent.loop] Run run_81dd4e2a32214baebf5b2fa65424f671: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-11 23:45:52,931 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 23:45:52,931 [INFO] [cdm.agent.loop] Run run_81dd4e2a32214baebf5b2fa65424f671: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-11 23:45:53,207 [WARNING] [cdm.agent.loop] Run run_81dd4e2a32214baebf5b2fa65424f671: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-11 23:45:53,246 [WARNING] [cdm.agent.loop] Run run_81dd4e2a32214baebf5b2fa65424f671: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-11 23:45:53,285 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=c778a4abdd75a761...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_e4c7ea4670634afc837950604e8ca5f9
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_81dd4e2a32214baebf5b2fa65424f671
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
        Execution ID:   run_81dd4e2a32214baebf5b2fa65424f671_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   26e6c2a32bc6186111563a393171e6d27b692e823a9bb0e6b22c8158c215f515
        HMAC Signature: f1d0adc57feb1989faeab497ae26fd4e6c61800c30d51f9bbcbee976ba3e415b
        Timestamp:      1797012952.8046584
    --- Step 2 Provenance ---
        Execution ID:   run_81dd4e2a32214baebf5b2fa65424f671_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   9960fac36b7d7b86455cf921d382e4f05d58778904d7a2582b6709ee78d42d12
        HMAC Signature: 5ecf71eda9587a0fcc64f5e58e81120c7abbe1a2dd4af566ae81285a3b23b3c7
        Timestamp:      1797012953.0835247

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```

---

## 3. Container Sandbox Tests (Docker)

### Commands Executed
```bash
pytest -rs --strict-markers -m requires_docker --junitxml=docker-results.xml
python scripts/check_no_skips.py docker-results.xml
```

### Verbatim Output (summary lines)
```text
7 passed, 810 deselected, 1 warning in 118.76s (0:01:58)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 7 executed tests in docker-results.xml.
```
