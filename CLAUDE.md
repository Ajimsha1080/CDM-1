# CDM-1 — Agent & Engineering Guidelines

This document establishes non-negotiable operational rules for all AI coding agents, maintainers, and contributors working on the CDM-1 (Cognitive Decision Model) codebase.

---

## 1. Core Agent Rules

1. **Fix Source, Not Tests**:
   - Always fix underlying source code and business logic.
   - Never alter, weaken, comment out, or delete tests to make a failing suite pass. If a test specifies an invariant, that invariant is law.

2. **No Skipping or Weakening Tests**:
   - `pytest.skip` is strictly forbidden in normal test suites.
   - Tests requiring optional external environments must be explicitly tagged with dedicated markers (`@pytest.mark.requires_docker`) and filtered cleanly in CI runner configurations.
   - The zero-skips gate (`scripts/check_no_skips.py`) must pass on every run.

3. **No Hand-Written Results or Mock Evidence**:
   - Never write "PASS", "verified", or synthetic metrics into reports or documentation by hand.
   - All reports (`docs/VERIFICATION.md`, CI badges, manifests) must be produced directly from live, verifiable command execution.

4. **Never Touch Keys or Signatures**:
   - Never hardcode, embed, forge, or tamper with private signing keys or cryptographic signatures.
   - Digital signature verification (Ed25519) and HMAC provenance records are active security mechanisms protecting artifact and execution integrity. Private keys reside strictly in secure environment variables or external KMS.

---

## 2. Architecture Overview

CDM-1 operates as an **LLM + CDM Control Loop**:
- **Layer 1: Foundation Model Layer** — Each tenant's own OpenAI-compatible LLM (`/v1/tenant/llm`, keys encrypted under `CDM_SECRETS_KEY`); otherwise the server's Groq model (`openai/gpt-oss-120b` by default; `GROQ_API_KEY`), none (`CDM_LLM_PROVIDER=none`), or the offline mock in tests. A tenant with its own LLM never falls back to the server's. Generates candidate tool calls and action proposals.
- **Domain packs** — `cdm/workflows/packs.py`: tenants define workflows as data (`/v1/workflows`); refunds are the `refund_request` example pack. A workflow's rules, saved or proposed, can be replayed on its decided cases next to always proposing the most common decision (`cdm/workflows/rule_check.py`, `POST /v1/workflows/{name}/rules/check`), so a bad rule shows before it meets a live case. `/v1/refunds` and the fixed-field decision endpoints (`/v1/decisions`, `/v1/predict`, `/v1/score`, `/v1/choice`, `/v1/classify`, `/v1/batch`) are legacy, kept for existing callers. Each workflow can train its own network (`cdm/learning/general_scorer.py`, `/v1/workflows/{name}/neural`), which retrains itself in the background once an approver has trained it; it runs in shadow only and never changes a proposal. Each workflow also has a world model (`cdm/world_model/workflow_model.py`, `/v1/workflows/{name}/world-model`) that predicts, per action, the recorded outcomes of similar cases (a linear model; below 100 cases, when it does not win, a nearest-neighbours model challenges the average (the median, for hours); from 100, a small neural network challenges whichever is used; each replaces it only if it wins on held-out cases), and says when a new case is unlike past ones (`assessment.familiarity`, with the closest past cases); for an unfamiliar case the tenant's LLM writes a review for the person (`cdm/workflows/unfamiliar.py`, `assessment.unfamiliar_review`); a pack's optional `goal` ranks the actions into `assessment.plan`; all of these are shown only and never change a proposal. A text encoder (`CDM_TEXT_ENCODER`, `cdm/memory/text_encoder.py`) lets memory, precedents, new networks, the world model and the familiarity check read by meaning; off in code unless named, on in the Docker image (MiniLM, pinned by revision and file hash). There is no pretrained customer-support network any more.
- **Layer 2: CDM Cognitive Engine** — Dual-memory (Episodic + Semantic), perception, world state tracking, context distillation.
- **Layer 3: Decision & Planning Engine** — Goal management, invariant policy gating, risk scoring, sequential planner, candidate ranking.
- **Layer 4: Execution & Feedback** — Container-sandboxed shell tool, hardened HTTP client, signed HMAC provenance audit trail, verifiable feedback back into Layer 2.

---

## 3. Standard Verification Commands

```bash
# Run standard test suite with zero skips:
pytest -rs --strict-markers -m "not requires_docker" --junitxml=test-results.xml
python scripts/check_no_skips.py test-results.xml

# Run end-to-end smoke test (unset CDM_ENV means production, which refuses to start without
# CDM_HMAC_SECRET of at least 32 bytes; locally, set CDM_ENV=development and a throwaway secret):
python scripts/smoke_test.py
```
