# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 00:40:21 +0530
- **Git Commit**: `bceb2ba`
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
679 passed, 6 deselected, 6 warnings in 165.50s (0:02:45)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 679 executed tests in test-results.xml.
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
2026-12-10 00:40:18,467 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 00:40:19,130 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 00:40:19,140 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 00:40:19,147 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 00:40:19,195 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 00:40:19,350 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 00:40:19,350 [INFO] [cdm.agent.loop] Run run_19f3617f235c436ea499202ab3b6fb80: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 00:40:19,522 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 00:40:19,522 [INFO] [cdm.agent.loop] Run run_19f3617f235c436ea499202ab3b6fb80: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 00:40:19,698 [WARNING] [cdm.agent.loop] Run run_19f3617f235c436ea499202ab3b6fb80: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 00:40:19,728 [WARNING] [cdm.agent.loop] Run run_19f3617f235c436ea499202ab3b6fb80: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 00:40:19,765 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=80d3ea547cedee68...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_2806369b9758448e835a292b558f8812
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_19f3617f235c436ea499202ab3b6fb80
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
        Execution ID:   run_19f3617f235c436ea499202ab3b6fb80_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   d375a0979d7ce802fb848b5c94838919e348854456135e2e91344bb35f725efe
        HMAC Signature: 2e28b6cdd9c2cc612261fa9d58a7873596349714890a02355c8e4e24067f517e
        Timestamp:      1796843419.4413955
    --- Step 2 Provenance ---
        Execution ID:   run_19f3617f235c436ea499202ab3b6fb80_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   8549d3ee3ecc237e2a33133f85270d6099bc27eef9ee803735ef98b47e0320a6
        HMAC Signature: 13eac781224c1eef32ce9ce3bafc4b3ec02cad314709909e5edcd24ae5c2182e
        Timestamp:      1796843419.6141727

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
