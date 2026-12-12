# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-12 13:05:21 +0530
- **Git Commit**: `0f71e24`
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
838 passed, 7 deselected, 6 warnings in 1096.12s (0:18:16)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 838 executed tests in test-results.xml.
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
2026-12-12 13:24:18,459 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-12 13:24:22,517 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-12 13:24:22,544 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-12 13:24:22,551 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-12 13:24:22,621 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-12 13:24:22,780 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 13:24:22,780 [INFO] [cdm.agent.loop] Run run_e06824452fdd44e786985089602a2c24: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-12 13:24:23,004 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 13:24:23,005 [INFO] [cdm.agent.loop] Run run_e06824452fdd44e786985089602a2c24: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-12 13:24:23,187 [WARNING] [cdm.agent.loop] Run run_e06824452fdd44e786985089602a2c24: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-12 13:24:23,217 [WARNING] [cdm.agent.loop] Run run_e06824452fdd44e786985089602a2c24: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-12 13:24:23,289 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=4d26d1b73a67e1fe...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_dff074dc116c44c69b9e9aca977efe4e
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_e06824452fdd44e786985089602a2c24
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
        Execution ID:   run_e06824452fdd44e786985089602a2c24_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   6f2656bd67e0064903582888ab596cfb0b4aaa7521e72cc9b25ec0b7acf747be
        HMAC Signature: 48e6bad8489fa7bbb9f63bf7d1458aa3dfe0542bea22afb77b1a083faa680eac
        Timestamp:      1797062062.9193065
    --- Step 2 Provenance ---
        Execution ID:   run_e06824452fdd44e786985089602a2c24_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   346ca0b23fc96f16cff03032842f947c9077aa4af5ac8d157725e47fc70b5c24
        HMAC Signature: 309f18ffee416f6555a12cbb984c68567ccec4ba73fd26e80f9ccc3910bddd94
        Timestamp:      1797062063.1050644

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
7 passed, 838 deselected, 1 warning in 77.41s (0:01:17)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 7 executed tests in docker-results.xml.
```
