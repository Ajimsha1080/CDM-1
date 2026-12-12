# Changelog

All notable changes to the CDM-1 project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [1.1.0] - 2026-12-12 (Pilot Release)

CDM is no longer a customer-support model. Any domain runs as a tenant-defined workflow, decided by rules and a
person, with learning shown beside the decision but never changing it.

### Added
- **Domain packs** (`cdm/workflows/packs.py`, `/v1/workflows`): a tenant defines a workflow's questions, records,
  policy, actions and rules as data, with no code. Rules are validated nested conditions (including `text_has` and
  `policy`); every reference and type is checked on save. Versions are kept, and a case is decided against the
  version it was assessed with. Example packs ship, among them `refund_request`.
- **Same safety for every domain**: attack-looking messages go to a person and never reach the LLM; an LLM answer
  counts only with a real quote from the message; caller/message disagreement goes to a person; every proposal
  waits for a person.
- **Tenant's own LLM** (`/v1/tenant/llm`, `POST /v1/tenant/llm/check`): any OpenAI-compatible API. Keys are encrypted
  at rest with AES-256-GCM under `CDM_SECRETS_KEY`, bound to the tenant and never returned. Private, loopback and
  cloud-metadata hosts are refused unless `CDM_LLM_ALLOW_PRIVATE_HOSTS=1`; connections are pinned to the checked
  IP, with no redirects and answers capped at 4 MB. A tenant with its own LLM never falls back to the server's.
  `GET /v1/tenant/llm` and `/v1/diagnostics` say where a tenant's messages go.
- **`CDM_LLM_PROVIDER=none`**: a server with no LLM of its own. Runs of tenants without one pause with a reason
  that says how to add one. docker-compose uses this by default.
- **LLM check** (`POST /v1/workflows/{name}/llm-check`): measures the tenant's LLM on its own labelled or reviewed
  messages; confident mistakes are counted apart from "unknown". A check counts only for the LLM and question
  wording it measured.
- **Earned autonomy** (`/v1/workflows/{name}/autonomy`): shadow, suggest or auto-eligible, earned from live
  agreement, reviewer-confirmed AI answers and the LLM check. Reported only; nothing acts without a person.
- **Rule check** (`POST /v1/workflows/{name}/rules/check`, SDK, playground): replays saved or proposed rules on a
  workflow's decided cases, per rule, next to always proposing the most common decision.
- **Per-workflow network** (`cdm/learning/general_scorer.py`, `/v1/workflows/{name}/neural`): trained on the
  workflow's decided cases, measured on recent cases it never saw, run in shadow only. Once an approver has
  trained it, it retrains itself in the background as decisions arrive, and a retrained network replaces the
  one in use only if it is not behind on held-out cases. Rare decisions are weighted up.
- **World model per workflow** (`cdm/world_model/workflow_model.py`, `/v1/workflows/{name}/world-model`):
  predicts, per action, the recorded outcomes of similar cases. A linear model, challenged by nearest neighbours
  below 100 cases and by a small neural network from 100; a challenger replaces it only if it wins on held-out
  cases. Hours use the per-action median. From 500 cases, rebuilds run in the background. Shown only.
- **Familiarity and unfamiliar-case review**: `assessment.familiarity` marks a case unlike past ones (facts,
  records, text records and, with an encoder, the message's meaning) and lists the closest past cases;
  for an unfamiliar case the tenant's LLM writes `assessment.unfamiliar_review` (`cdm/workflows/unfamiliar.py`).
  Advice only.
- **Goals and plans**: a pack's optional `goal` weights recorded outcomes and ranks the actions into
  `assessment.plan`, with a `plan_check` on decided cases. `used_for_decision` is always false.
- **Outcomes and precedents**: recorded results per action (resolved, reopened, success, hours) are shown on new
  cases; similar decided cases can escalate a proposal to a person but never create an action. Meaning-based
  precedent matching is opt-in (`CDM_SEMANTIC_PRECEDENTS=1`).
- **Optional text encoder** (`CDM_TEXT_ENCODER`, `cdm/memory/text_encoder.py`): memory, precedents, new networks,
  the world model and familiarity read by meaning. Off in code unless named; on in the Docker image, which bundles
  all-MiniLM-L6-v2 pinned by revision and checked against its file hashes. `scripts/measure_text_encoders.py`
  measures encoders on a team's own labelled cases ([docs/TEXT_ENCODERS.md](docs/TEXT_ENCODERS.md)).
- **Case erasure** (`POST /v1/workflows/{name}/cases/{id}/erase`): removes a case's content from the case store,
  precedents other cases kept, past-case matching, the world model and every stored network of the workflow, then
  rebuilds the database file. The decision record stays for audit.
- **Bulk import** (`POST /v1/workflows/{name}/cases/import`): up to 200 decided past cases per request, all or
  nothing, safe to rerun by `external_id` (erased cases are not brought back). Imported cases never count toward
  autonomy.
- **Pilot report** (`GET /v1/workflows/{name}/report`, `scripts/pilot_report.py`): rules, shadow network, AI answers
  and predictions against what reviewers decided and what followed, each figure with its case count and next to
  a baseline; marked not enough to judge below 30 cases. Imported history is never counted.
- **Python SDK** `cdm.workflows`: workflows, cases, decisions, outcomes, erasure, batched import, stats, autonomy,
  network, world model and report. Honours `Retry-After`; retries reads only after a lost connection.
- **Playground**: a Workflows & LLM page (tenant LLM settings, pack editor, case review, decided cases, outcomes,
  erasure, learning panel, rule check, unfamiliar-case reviews).
- **Real-data check** (`scripts/real_data_check.py`, [docs/REAL_DATA_CHECK.md](docs/REAL_DATA_CHECK.md)): runs CDM on
  public data (CFPB consumer complaints, GitHub issues from GH Archive) as history and live cases, with the rule
  check, the network, the world model and the pilot report; with `GROQ_API_KEY`, also the LLM's facts, unfamiliar-case
  reviews, document answers and agent tasks. The document is written from the run.
- Training export for any workflow, carrying the recorded outcome and gated by consent.
- [docs/WORKFLOWS.md](docs/WORKFLOWS.md): how a business connects its LLM, defines a pack, reviews cases and
  earns trust.

### Changed
- **The decision core is rules-only**, in production too; production no longer requires signed weights to start.
  Its risk, priority and confidence are heuristic and marked uncalibrated.
- The server LLM is Groq (`cdm/llm/groq_provider.py`, default `openai/gpt-oss-120b`, `GROQ_API_KEY`), `none`, or
  the offline mock in tests. It waits out rate limits as long as Groq asks, refuses plain-http addresses and
  redirects, and treats refusals and cut-off answers as errors. Any other `CDM_LLM_PROVIDER` value is refused.
- Refunds run as the `refund_request` pack. `/v1/refunds`, `/v1/decisions`, `/v1/predict`, `/v1/score`,
  `/v1/choice`, `/v1/classify` and `/v1/batch` are legacy, kept for existing callers; `/v1/refunds` reaches only
  refund cases.
- Document answers ignore stopwords, weight words by rarity and count titles, so a question no document answers
  gets "not found". Production answers cite only uploaded documents; demo documents load only outside production.
- Agent tools return paths relative to the tenant's workspace. An agent cannot declare a task done before a step
  has succeeded, and the loop ranks down an action that failed on the previous step.
- Runs that handle content resembling instructions need a person for every non-read action.
- The playground dashboard shows measured latency and honest API status.

### Removed
- **The pretrained customer-support network**, with its training and release tooling and signed weights. There is
  no pretrained network.
- The experimental refund-only reader.
- The Anthropic provider and the server-side local OpenAI-compatible provider, and the `anthropic` dependency.
  (Local and other OpenAI-compatible LLMs are now a tenant's own LLM.)
- Image/OCR processing; invented OCR and web results.

### Fixed
- **Sandbox**: the pinned Alpine digest did not exist, so no sandbox container could start; it now pins the
  official `alpine:3.22` index digest. The workspace is mounted read-only (a command in the sandbox could delete
  host files in the working directory).
- **Policy gate**: an execute tool whose command the gate cannot read (e.g. `{"cmd": ...}`) is blocked; unspaced
  shell operators, git tools escaping the sandbox, `act_`-prefixed sensitive actions and a cents-parsing bypass
  are caught.
- Cross-tenant document metadata, duplicate approvals and audit index deletion.
- A failed audit step write no longer leaves the trail looking truncated or tampered with.
- Erasure: an erased case's embedding leaves the precedent cache, and a world model built during an erasure is not
  kept.
- Concurrent cases can no longer read each other's text-meaning predictions; repeated messages no longer crash the
  world model; unknown facts alone no longer make every case unfamiliar.
- Stuck and interrupted runs, LLM outages, failed commands counted as success, and a retraining crash.
- Bad tool arguments go back to the model as a failed step instead of stopping the run for a person: an empty search
  query stopped the agent. Three failures in a row still stop it.
- When resampling does not help, a complete tool call the model kept giving (gpt-oss on Groq) is read as the agent's
  proposal, marked as given without a reason; it goes through the policy gate like any other.
- A read-only agent step is no longer held for approval by the decision core's risk for the task's wording: asked to
  fix a test that "fails", the agent could not list a directory without a person. The risk is still recorded; writes,
  commands and network calls still need approval.
- Document answers fold word forms ('sandboxed' matches 'sandbox', 'shipped' matches 'ship'): on CDM's own documents
  the question on the sandbox user found the right passage only after this.
- The Groq provider samples a request again (at most twice) when the model answers with a tool call nobody offered
  (HTTP 400 `tool_use_failed`, seen with `gpt-oss-120b` in agent runs); it was read as missing JSON-schema support
  and the run paused.
- Autonomy is no longer earned by agreement below always proposing the most common decision on the same cases: on
  real complaints, rules agreeing 84% reached 'suggest' where that baseline scored 86%.
- Rule results are no longer labelled neural, and choice confidence is no longer called calibrated.

### Security
- `pypdf` 5.9.0 → 6.21.4 (it parses PDFs uploaded to `/v1/documents/upload`).
- README and playground examples no longer use keys the server refuses; secret-scan findings in history reviewed
  and recorded in `.gitleaksignore`.

---

## [0.1.0] - 2026-11-09 (Alpha Release)

### Added
- **4-Layer Agent Control Loop** (`cdm/agent/loop.py`):
  - Layer 1 Foundation Model Provider Interface (`cdm/llm/`) with Anthropic Claude, OpenAI-compatible local models, and offline mock fallbacks.
  - Layer 2 Cognitive Engine integration providing episodic memory search, semantic procedural rules, and relational world state transitions.
  - Layer 3 Deterministic Policy Gate (`cdm/gate/policy_gate.py`) evaluating hard prohibited actions, preconditions, financial limits, and neural risk scores.
  - Layer 4 Sandboxed Tools (`cdm/execution/tools/`) including timeout-bounded shell, jail-enforced file read/write/edit, and allowlisted HTTP calls.
  - Independent Ground-Truth Outcome Verifier (`cdm/execution/verifier.py`) inspecting real disk and metric states rather than trusting LLM self-reporting.
  - Tamper-evident HMAC-SHA256 signed provenance audit trail (`cdm/execution/audit.py`) with key ID rotation.
- **Agent REST API Endpoints**:
  - `POST /v1/agent/runs` - Start or execute an agent control loop run.
  - `GET /v1/agent/runs/{id}` - Retrieve run history and pending approval state.
  - `POST /v1/agent/runs/{id}/approve` - Operator approval gate to execute high-risk operations.
  - `POST /v1/agent/runs/{id}/reject` - Operator rejection gate with structured reason.
- **API Key Management CLI** (`scripts/create_api_key.py`):
  - CLI commands to generate (`--create`), display (`--list`), and revoke (`--revoke`) persistent cryptographic API keys.
- **Empirical Evaluation Benchmark** (`research/agent_eval/`):
  - 30 evaluation tasks in customer support and refund operations comparing LLM Alone, LLM + Policy Gate, and LLM + Gate + Cognitive Memory.
- **Adversarial Test Suite** (`tests/test_adversarial.py`):
  - Tests covering prompt injection in tool outputs, malformed JSON repair, prohibited tool interception, cross-tenant isolation, and budget exhaustion.
- **Automated CI Workflow** (`.github/workflows/ci.yml`):
  - GitHub Actions pipeline covering clean dependency installation, 0-skip pytest execution, secret scanning, and containerized `/v1/ready` readiness probe.

### Changed
- Converted repository from a standalone classifier model into an open-source autonomous agent control loop.
- Relocated research code, datasets, and scientific documentation under `research/`.
- Made neural weights strictly optional: if `model.safetensors` is absent, the system falls back to a deterministic rule-based scorer and passes `/v1/ready` with HTTP 200.
- Pinned ModernBERT backbone revision (`8949b909ec900327062f0ebf497f51aef5e6f0c8`) with offline `local_files_only` support.
- Hardened Docker container to multi-stage build, non-root user (`cdmuser`), and python-native healthcheck without external build tools.
- Set production mode as default (`CDM_ENV=production`) and eliminated hardcoded demo credentials.
