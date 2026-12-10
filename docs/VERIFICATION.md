# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 14:30:53 +0530
- **Git Commit**: `1ff5864`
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
723 passed, 6 deselected, 6 warnings in 243.41s (0:04:03)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 723 executed tests in test-results.xml.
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
2026-12-10 14:30:40,805 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 14:30:51,801 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 14:30:51,830 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 14:30:51,836 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 14:30:51,880 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 14:30:52,028 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 14:30:52,028 [INFO] [cdm.agent.loop] Run run_1d9d570bdb75447dad6f9717140c2cb5: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 14:30:52,190 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 14:30:52,190 [INFO] [cdm.agent.loop] Run run_1d9d570bdb75447dad6f9717140c2cb5: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 14:30:52,347 [WARNING] [cdm.agent.loop] Run run_1d9d570bdb75447dad6f9717140c2cb5: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 14:30:52,375 [WARNING] [cdm.agent.loop] Run run_1d9d570bdb75447dad6f9717140c2cb5: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 14:30:52,409 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=30c345d8141ead40...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_7772a3dcb12b4c0ba0f729d1c28e49d1
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_1d9d570bdb75447dad6f9717140c2cb5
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
        Execution ID:   run_1d9d570bdb75447dad6f9717140c2cb5_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   894b94a81b3b4a4aa16125fb24c5f199879507f3bc296190642f9e9e31d52b2f
        HMAC Signature: ae0f8cde09d9e42d8bc5bcb74e1d34877348decf17f0afbfc6f42106d990ccb1
        Timestamp:      1796893252.108994
    --- Step 2 Provenance ---
        Execution ID:   run_1d9d570bdb75447dad6f9717140c2cb5_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   71f006a09ca015a8c3313a0c52c84a6ddabba5089735ee60ab996f8ddcb8af65
        HMAC Signature: f51e26c3c035a855c0e2118775d893c9b5861c918fd0a4ce03d4ef2a09e81737
        Timestamp:      1796893252.2761612

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
