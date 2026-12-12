# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-12 17:29:16 +0530
- **Git Commit**: `6d2f9e9`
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
843 passed, 7 deselected, 6 warnings in 549.68s (0:09:09)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 843 executed tests in test-results.xml.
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
2026-12-12 17:38:47,571 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-12 17:38:55,253 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-12 17:38:55,282 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-12 17:38:55,289 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-12 17:38:55,336 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-12 17:38:55,486 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 17:38:55,487 [INFO] [cdm.agent.loop] Run run_3948cc3d52b84edb9965950fc5282789: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-12 17:38:55,645 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 17:38:55,645 [INFO] [cdm.agent.loop] Run run_3948cc3d52b84edb9965950fc5282789: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-12 17:38:55,805 [WARNING] [cdm.agent.loop] Run run_3948cc3d52b84edb9965950fc5282789: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-12 17:38:55,830 [WARNING] [cdm.agent.loop] Run run_3948cc3d52b84edb9965950fc5282789: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-12 17:38:55,861 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=f0ecc601d09527be...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_8f1000cb68da4660bd5517c15c0f8515
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_3948cc3d52b84edb9965950fc5282789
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
        Execution ID:   run_3948cc3d52b84edb9965950fc5282789_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   cb3f72a5b7a8226f1d0855024cff26ca1f08ce9f7edf4f17d34090fcf9ad6c7b
        HMAC Signature: 62f84a8e61098ad7a20a1fb0316486b0922be7fe36a35b0444d4856daa28824c
        Timestamp:      1797077335.5673854
    --- Step 2 Provenance ---
        Execution ID:   run_3948cc3d52b84edb9965950fc5282789_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   258d0629be1adfd9fc713af70a9d697cd2a27c722be894939813b6153c6c7492
        HMAC Signature: fd65944735f9d5e98ec756490741b453379b9668e198996859b366c84c20435f
        Timestamp:      1797077335.7326138

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
