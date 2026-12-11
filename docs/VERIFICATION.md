# CDM-1 End-to-End Verification Record

> [!NOTE]
> Generated from live command output. Verification scenarios use synthetic data. CDM ships no pretrained network:
> the decision core is rules, and each workflow's own network runs in shadow only.

## Environment Details
- **Date / Timestamp**: 2026-12-11 20:00:24 +0530
- **Git Commit**: `b44ac0e`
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
792 passed, 6 deselected, 6 warnings in 520.15s (0:08:40)
[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of 792 executed tests in test-results.xml.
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
2026-12-11 20:00:11,234 [INFO] [cdm.api] Starting the CDM decision core (rules; production_mode=False)...
2026-12-11 20:00:21,969 [WARNING] [cdm.llm] GROQ_API_KEY is not set: using the deterministic MOCK LLM. Agent actions are scripted, not model-generated. Set CDM_REQUIRE_REAL_LLM=1 to refuse to start instead.
2026-12-11 20:00:22,000 [INFO] [cdm.api] CDM decision core and cognitive engine started.
2026-12-11 20:00:22,008 [INFO] [httpx] HTTP Request: GET http://testserver/v1/ready "HTTP/1.1 200 OK"
2026-12-11 20:00:22,051 [INFO] [httpx] HTTP Request: POST http://testserver/v1/decisions "HTTP/1.1 200 OK"
2026-12-11 20:00:22,212 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 20:00:22,213 [INFO] [cdm.agent.loop] Run run_b67173b14aad4a4eae5513aca96f8bba: Step 1 action 'read_file' failed. Triggering replanning...
2026-12-11 20:00:22,436 [ERROR] [cdm.execution.tools] Error executing tool 'read_file': File not found: status.txt
2026-12-11 20:00:22,436 [INFO] [cdm.agent.loop] Run run_b67173b14aad4a4eae5513aca96f8bba: Step 2 action 'read_file' failed. Triggering replanning...
2026-12-11 20:00:22,607 [WARNING] [cdm.agent.loop] Run run_b67173b14aad4a4eae5513aca96f8bba: Step 3 loop detected for action 'read_file'. Halting repeated action.
2026-12-11 20:00:22,648 [WARNING] [cdm.agent.loop] Run run_b67173b14aad4a4eae5513aca96f8bba: Metacognitive recurring failure threshold exceeded (3 failures).
2026-12-11 20:00:22,682 [INFO] [httpx] HTTP Request: POST http://testserver/v1/agent/runs "HTTP/1.1 200 OK"
======================================================================
CDM-1 END-TO-END VERIFICATION SMOKE TEST
======================================================================

[Step 1] Checking service readiness probe (/v1/ready)...
    [+] /v1/ready status: ready (mode=None)

[Step 2] Generating Tenant API Key via PersistentApiKeyManager...
    [+] Generated API Key: cdm_develope... (hash=0f51514e5a02eee0...)

[Step 3] Submitting operational decision request to POST /v1/decisions...
    [+] Decision ID: dec_f32d87169ae94b1cb4a8bbf888d0e528
    [+] Decision:    YES (conf=0.7)
    [+] Score:       None | Risk: 0.3

[Step 4] Submitting multi-turn agent task to POST /v1/agent/runs...
    [+] Agent Run ID:     run_b67173b14aad4a4eae5513aca96f8bba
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
        Execution ID:   run_b67173b14aad4a4eae5513aca96f8bba_step_1_seq_1
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   c4b8b8cd6fefe7093baa006e496b382017abd63f5e511998d4935169065d6b50
        HMAC Signature: 2f58fbceb2007b43588f1e3540928016c57d7cda1f48eae15f28aa1a9190461b
        Timestamp:      1796999422.3044956
    --- Step 2 Provenance ---
        Execution ID:   run_b67173b14aad4a4eae5513aca96f8bba_step_2_seq_2
        Tenant ID:      tenant_smoke_test
        Key ID:         cdm-prov-v1
        Model:          CDM-1-Control-Loop (v1.0.0)
        Payload Hash:   2629d2f4cd6f2ebde74f90b3dbdfded9a266c84c854790f60dc108a3b8147224
        HMAC Signature: a1e3d556e3366ec648a707a0053dac623716c96ad2535fe510eaf56aaf573079
        Timestamp:      1796999422.533303

======================================================================
RESULT: PASS — All end-to-end smoke tests and HMAC verifications succeeded.
======================================================================
```
