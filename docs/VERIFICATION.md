# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-11 19:43:47 +0530
- **Git Commit**: `5fc3c6c`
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
778 passed, 6 deselected, 6 warnings in 511.25s (0:08:31)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 778 executed tests in test-results.xml.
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
2026-12-11 19:43:45,439 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-11 19:43:46,055 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-11 19:43:46,065 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-11 19:43:46,071 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-11 19:43:46,116 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-11 19:43:46,270 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 19:43:46,270 [INFO] [cdm.agent.loop] Run run_987571425df74a289a1f9ca82e34c99e: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-11 19:43:46,438 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 19:43:46,438 [INFO] [cdm.agent.loop] Run run_987571425df74a289a1f9ca82e34c99e: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-11 19:43:46,610 [WARNING] [cdm.agent.loop] Run run_987571425df74a289a1f9ca82e34c99e: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-11 19:43:46,635 [WARNING] [cdm.agent.loop] Run run_987571425df74a289a1f9ca82e34c99e: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-11 19:43:46,668 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=057e7e7461f3ef5a...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_6f8bf1341c1d46e7bb265184a7870083
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_987571425df74a289a1f9ca82e34c99e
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
        Execution ID:   run_987571425df74a289a1f9ca82e34c99e_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   bc8c5573e072b0ff68a9a3506bfd12123a4232abb8fda9033064a55c517cc284
        HMAC Signature: a128811fa70b0312332fd942cedfcb33159094e57b5254f91a885e8ba72794c6
        Timestamp:      1796998426.355543
    --- Step 2 Provenance ---
        Execution ID:   run_987571425df74a289a1f9ca82e34c99e_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   88c1f4132b16b14a0456aab2d61f598ad5c4e0f6146c0c9c09b7b3fcfb51b809
        HMAC Signature: eb5e0210809d05b28dda73fb41acbc167431fe470c511bac4cb8c09ca2de594d
        Timestamp:      1796998426.5312338

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
