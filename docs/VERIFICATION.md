# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-12 19:44:18 +0530
- **Git Commit**: `0e5caff`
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
846 passed, 7 deselected, 6 warnings in 414.60s (0:06:54)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 846 executed tests in test-results.xml.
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
2026-12-12 19:51:27,527 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-12 19:51:33,264 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-12 19:51:33,284 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-12 19:51:33,289 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-12 19:51:33,314 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-12 19:51:33,391 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 19:51:33,391 [INFO] [cdm.agent.loop] Run run_05c0b6254b384d0cb0b52f2fe6365d70: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-12 19:51:33,479 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 19:51:33,479 [INFO] [cdm.agent.loop] Run run_05c0b6254b384d0cb0b52f2fe6365d70: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-12 19:51:33,564 [WARNING] [cdm.agent.loop] Run run_05c0b6254b384d0cb0b52f2fe6365d70: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-12 19:51:33,578 [WARNING] [cdm.agent.loop] Run run_05c0b6254b384d0cb0b52f2fe6365d70: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-12 19:51:33,596 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=fa343dcef90ce9e8...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_e8c292fbc60d42e2921704a327574a01
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_05c0b6254b384d0cb0b52f2fe6365d70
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
        Execution ID:   run_05c0b6254b384d0cb0b52f2fe6365d70_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   d8c0cbf7f20bce636056ffcb970b0997252da1321a844b404ebf7b37fd363d80
        HMAC Signature: 97e0b183794f39dae425991409f06efa1604dcc2a9abc3b224738ded902dcd4a
        Timestamp:      1797085293.4335144
    --- Step 2 Provenance ---
        Execution ID:   run_05c0b6254b384d0cb0b52f2fe6365d70_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   76539c7825ad73bc12ca013b079fbb1c8741b06b3960710c1df8f04e213fbe9b
        HMAC Signature: 5d31be44f7b0a133b118f152b9e26ff99b850827c2157c2d8ce0b70f92413e0b
        Timestamp:      1797085293.5228639

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
