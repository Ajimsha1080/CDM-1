# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-10 10:58:48 +0530
- **Git Commit**: `32b324a`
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
709 passed, 6 deselected, 6 warnings in 156.13s (0:02:36)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 709 executed tests in test-results.xml.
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
2026-12-10 10:58:39,456 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-10 10:58:47,176 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-10 10:58:47,196 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-10 10:58:47,201 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-10 10:58:47,228 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-10 10:58:47,311 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 10:58:47,311 [INFO] [cdm.agent.loop] Run run_f7dab2fb3bb84461a49470f698f19a94: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-10 10:58:47,409 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-10 10:58:47,409 [INFO] [cdm.agent.loop] Run run_f7dab2fb3bb84461a49470f698f19a94: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-10 10:58:47,496 [WARNING] [cdm.agent.loop] Run run_f7dab2fb3bb84461a49470f698f19a94: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-10 10:58:47,512 [WARNING] [cdm.agent.loop] Run run_f7dab2fb3bb84461a49470f698f19a94: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-10 10:58:47,531 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=7689e9ef2e181ea1...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_314488c365cd4b5293171d591dd2804b
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_f7dab2fb3bb84461a49470f698f19a94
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
        Execution ID:   run_f7dab2fb3bb84461a49470f698f19a94_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   b0ce8342abc6747505b7a1a2d73de416b2b849497e2155d2c3cd80f967875e28
        HMAC Signature: 127fef5a61dcf894e28aa8ae4935146cdadd8ec6461117ef2afaf2ca3e6191da
        Timestamp:      1796880527.3544083
    --- Step 2 Provenance ---
        Execution ID:   run_f7dab2fb3bb84461a49470f698f19a94_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   5e73920c9cfca499d193966a4feb13f44c4423dabc9070c30bda1f472d7b8481
        HMAC Signature: c783d0b3a17e00ebc8ef4f93b689b66ec4127028800f972b65e48225d92cd339
        Timestamp:      1796880527.4559238

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
