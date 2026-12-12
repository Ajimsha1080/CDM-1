# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-12 17:11:41 +0530
- **Git Commit**: `04263d9`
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
842 passed, 7 deselected, 6 warnings in 507.18s (0:08:27)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 842 executed tests in test-results.xml.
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
2026-12-12 17:20:30,131 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-12 17:20:47,294 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-12 17:20:47,324 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-12 17:20:47,330 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-12 17:20:47,375 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-12 17:20:47,531 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 17:20:47,531 [INFO] [cdm.agent.loop] Run run_9cc97f9ffdc84a7f81b1cb3806c2aee6: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-12 17:20:47,699 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 17:20:47,699 [INFO] [cdm.agent.loop] Run run_9cc97f9ffdc84a7f81b1cb3806c2aee6: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-12 17:20:47,874 [WARNING] [cdm.agent.loop] Run run_9cc97f9ffdc84a7f81b1cb3806c2aee6: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-12 17:20:47,902 [WARNING] [cdm.agent.loop] Run run_9cc97f9ffdc84a7f81b1cb3806c2aee6: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-12 17:20:47,932 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=04b8fd6a6585a229...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_2f3e715a7c534147995ffb8df574ce54
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_9cc97f9ffdc84a7f81b1cb3806c2aee6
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
        Execution ID:   run_9cc97f9ffdc84a7f81b1cb3806c2aee6_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   63e26639396f3ae73864c41ebc149d7f5e34f7867f28646874377b26438edf60
        HMAC Signature: 487fef033115786503a048ebf087aff4cd079c924ec7f6d88f272fa71bbce84f
        Timestamp:      1797076247.6160858
    --- Step 2 Provenance ---
        Execution ID:   run_9cc97f9ffdc84a7f81b1cb3806c2aee6_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   c6114d41bf1b4673fe2165e1dd2f408758edfcc138e22aeeeb56a5b33569a043
        HMAC Signature: 5107aff99551f87b411d99bdc24a91b5e2811ab7be90e011570782bca9512243
        Timestamp:      1797076247.792876

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
