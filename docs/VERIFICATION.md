# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-11 01:12:29 +0530
- **Git Commit**: `9cf5165`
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
772 passed, 6 deselected, 6 warnings in 929.56s (0:15:29)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 772 executed tests in test-results.xml.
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
2026-12-11 01:11:52,003 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-11 01:12:13,558 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-11 01:12:13,594 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-11 01:12:13,604 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-11 01:12:13,678 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-11 01:12:13,924 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 01:12:13,925 [INFO] [cdm.agent.loop] Run run_16d6e785e66244438bc62d5db525d9ec: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-11 01:12:14,177 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 01:12:14,177 [INFO] [cdm.agent.loop] Run run_16d6e785e66244438bc62d5db525d9ec: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-11 01:12:14,364 [WARNING] [cdm.agent.loop] Run run_16d6e785e66244438bc62d5db525d9ec: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-11 01:12:14,402 [WARNING] [cdm.agent.loop] Run run_16d6e785e66244438bc62d5db525d9ec: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-11 01:12:14,434 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=0c53f886e29e9458...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_90d1d82c335b4ee3aa80fcc739c013f1
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_16d6e785e66244438bc62d5db525d9ec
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
        Execution ID:   run_16d6e785e66244438bc62d5db525d9ec_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   3c184c4f495d5cbdb5a4d74fb0a37a5774d52b9134b0bc378db67b0e0aef75f4
        HMAC Signature: 69a6f92c594e0ed798064dfb503431d147b937293967deba8ce45864543644d8
        Timestamp:      1796931734.0519314
    --- Step 2 Provenance ---
        Execution ID:   run_16d6e785e66244438bc62d5db525d9ec_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   940406027b4afe0c81175b88b1033e424555e562ad7f26c5db55ae6f4b664910
        HMAC Signature: 709c52b6b6285b470562524da9bceb877d1714f3e0644b705982b3c5a0a43a05
        Timestamp:      1796931734.2796824

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
