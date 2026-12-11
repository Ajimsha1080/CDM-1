# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-12 03:35:19 +0530
- **Git Commit**: `6a45c6a`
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
830 passed, 7 deselected, 6 warnings in 312.99s (0:05:12)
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
2026-12-12 03:35:18,141 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-12 03:35:18,473 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-12 03:35:18,478 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-12 03:35:18,482 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-12 03:35:18,508 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-12 03:35:18,581 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 03:35:18,581 [INFO] [cdm.agent.loop] Run run_1a55f6388a924b1bb7e47c866db33e63: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-12 03:35:18,664 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-12 03:35:18,664 [INFO] [cdm.agent.loop] Run run_1a55f6388a924b1bb7e47c866db33e63: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-12 03:35:18,750 [WARNING] [cdm.agent.loop] Run run_1a55f6388a924b1bb7e47c866db33e63: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-12 03:35:18,764 [WARNING] [cdm.agent.loop] Run run_1a55f6388a924b1bb7e47c866db33e63: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-12 03:35:18,781 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=078d580063eb887e...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_fe0da177b7544a46b96d53a1bc9a570e
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_1a55f6388a924b1bb7e47c866db33e63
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
        Execution ID:   run_1a55f6388a924b1bb7e47c866db33e63_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   44c7b79ff3517faa0e5b2464b695dea9c1f5db0f0d453855beb65e4c9d116cb9
        HMAC Signature: 382a509d5d18663be0bbfa0b405d2634f0a9ee08ba8920ba7410b73ea2c5870a
        Timestamp:      1797026718.619734
    --- Step 2 Provenance ---
        Execution ID:   run_1a55f6388a924b1bb7e47c866db33e63_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   c5033b0b2fca33f9190d5b11324aca658ff24903d924d51afacc8c18205d2abb
        HMAC Signature: 334a32145afc92e0b1288875180691da5bf4bf5f72a620ed13e5fe10ade0f636
        Timestamp:      1797026718.7080274

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
