# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 14:53:42 +0530
- **Git Commit**: `3aba0da`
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
728 passed, 6 deselected, 6 warnings in 186.48s (0:03:06)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 728 executed tests in test-results.xml.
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
2026-12-10 14:53:39,919 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 14:53:40,814 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 14:53:40,828 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 14:53:40,834 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 14:53:40,861 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 14:53:40,939 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 14:53:40,939 [INFO] [cdm.agent.loop] Run run_a64c2441e3fc4a5a8e11710cec3828fc: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 14:53:41,022 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 14:53:41,023 [INFO] [cdm.agent.loop] Run run_a64c2441e3fc4a5a8e11710cec3828fc: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 14:53:41,110 [WARNING] [cdm.agent.loop] Run run_a64c2441e3fc4a5a8e11710cec3828fc: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 14:53:41,128 [WARNING] [cdm.agent.loop] Run run_a64c2441e3fc4a5a8e11710cec3828fc: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 14:53:41,151 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=1bca849178c9b748...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_b5dc73c74baf40bf818f4d378bb7113e
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_a64c2441e3fc4a5a8e11710cec3828fc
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
        Execution ID:   run_a64c2441e3fc4a5a8e11710cec3828fc_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   d3797465cc92ba39604fbecd080a6bd8bc19f5cfe5b8bde6c818b25db1697287
        HMAC Signature: 9b4c62528ea4d6696ce1aec47dba5191b80b2f82165c1c1d47a9289df2fc62cb
        Timestamp:      1796894620.9800465
    --- Step 2 Provenance ---
        Execution ID:   run_a64c2441e3fc4a5a8e11710cec3828fc_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   5bf12aeb580ae619cb748025148c437605b437d78799bdf33c5f364ff5ade0a0
        HMAC Signature: f6b2c8d18cd5c9e09e7d286d28a44b1e2f741b6b6c0ad492093e93c8f7bc653f
        Timestamp:      1796894621.067364

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
