# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 03:26:47 +0530
- **Git Commit**: `4cc3ad0`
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
703 passed, 6 deselected, 6 warnings in 125.55s (0:02:05)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 703 executed tests in test-results.xml.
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
2026-12-10 03:26:39,623 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 03:26:45,933 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 03:26:45,950 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 03:26:45,956 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 03:26:45,981 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 03:26:46,056 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 03:26:46,057 [INFO] [cdm.agent.loop] Run run_edd33fc810554c698cd75e6101ee4b1e: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 03:26:46,139 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 03:26:46,139 [INFO] [cdm.agent.loop] Run run_edd33fc810554c698cd75e6101ee4b1e: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 03:26:46,231 [WARNING] [cdm.agent.loop] Run run_edd33fc810554c698cd75e6101ee4b1e: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 03:26:46,246 [WARNING] [cdm.agent.loop] Run run_edd33fc810554c698cd75e6101ee4b1e: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 03:26:46,266 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=95449691025933bd...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_90933f74dd854ed3b5b06b3e8c5a7693
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_edd33fc810554c698cd75e6101ee4b1e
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
        Execution ID:   run_edd33fc810554c698cd75e6101ee4b1e_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   63f58153650878087e060dcd3bfe14b64d8c92d7682d9eacdf60fdb52ad8977a
        HMAC Signature: 0e3f362e88c890e94bd59784f08f30a4feab4cf270a07746d02df41947698bdd
        Timestamp:      1796853406.097067
    --- Step 2 Provenance ---
        Execution ID:   run_edd33fc810554c698cd75e6101ee4b1e_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   a497f3d57bfe372e42aa5bc5dffee740058e0b9d5e1ed16d9e04dc6aabe28136
        HMAC Signature: 1dbe1be1c4382ab36d0c854fe8f00239309cd866e2c100b5370a38369b3b7385
        Timestamp:      1796853406.1836507

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
