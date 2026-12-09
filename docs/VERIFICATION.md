# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 02:41:59 +0530
- **Git Commit**: `37935db`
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
701 passed, 6 deselected, 6 warnings in 130.60s (0:02:10)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 701 executed tests in test-results.xml.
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
2026-12-10 02:41:47,244 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 02:41:57,664 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 02:41:57,683 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 02:41:57,688 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 02:41:57,716 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 02:41:57,800 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 02:41:57,800 [INFO] [cdm.agent.loop] Run run_11ad9d90ba7c4b2a85a571534d342a91: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 02:41:57,884 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 02:41:57,884 [INFO] [cdm.agent.loop] Run run_11ad9d90ba7c4b2a85a571534d342a91: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 02:41:57,997 [WARNING] [cdm.agent.loop] Run run_11ad9d90ba7c4b2a85a571534d342a91: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 02:41:58,020 [WARNING] [cdm.agent.loop] Run run_11ad9d90ba7c4b2a85a571534d342a91: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 02:41:58,038 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=c8af22a81269e73b...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_e4da79be20d34224aa4d66af2a4c0a90
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_11ad9d90ba7c4b2a85a571534d342a91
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
        Execution ID:   run_11ad9d90ba7c4b2a85a571534d342a91_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   1e2f2e52d5c7d6798435695fc67e558a9601e7ccb69cfe8aba900cde2757e323
        HMAC Signature: deaf2940ab1b25c7ac9387c4f2ef8b506d4a0ef4b19275c6b3976778130abb8c
        Timestamp:      1796850717.8412173
    --- Step 2 Provenance ---
        Execution ID:   run_11ad9d90ba7c4b2a85a571534d342a91_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   b395574d62a01e9bc71a106dce5e670c9d161e3a1c075b1a1f3675e5389745b2
        HMAC Signature: 83aed4ba1dee1fd1c1aeb3c0ca704711373f26c885d7dee5d2416681d5a2f50d
        Timestamp:      1796850717.9340425

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
