# CDM-1 Known Operational Limitations

## 1. Scope and Architecture Boundaries

1. **Non-AGI / Specialized Domain Decision Engine**:
   - CDM-1 is a decision and control loop system: deterministic rules and policy gating, memory of past decisions, the tenant's own LLM, and a network learned per workflow (shadow only).
   - It is not an Artificial General Intelligence (AGI) and does not possess biological consciousness, intentionality, or unbounded autonomous agency.
   - There is no pretrained neural network. The built-in decision core is rules: its risk, priority and confidence are heuristic and marked uncalibrated (`used_neural_inference: false`).

2. **Dataset Composition Disclosure**:
   - `research/datasets/` holds 308 training records, 97.4% synthetic. They are used only for engine comparisons (`research/benchmarks/compare_engines.py`); no shipped network is trained on them.

3. **Domains and Learning**:
   - Every domain runs through tenant-defined domain packs (`/v1/workflows`): rules, policy, memory of past decisions and a person decide. Each workflow can train its own network on its decided cases (`/v1/workflows/{name}/neural`), which then retrains itself in the background as decisions arrive; it runs in shadow mode only, is shown and measured, and never changes a proposal. With few cases it learns little, and until a workflow has real decisions there is nothing to learn from.
   - Without a text encoder (`CDM_TEXT_ENCODER`: on in the Docker image, which includes MiniLM; off when run outside Docker unless named) the network and memory read hashed words, not meaning: they learn wording they have seen, and can miss new phrasings. On AI-made messages of three domains, reading facts from an encoder's vectors scored 0.59-0.77 (mean over each domain's facts) against 0.46-0.56 from hashed words; on loan and access messages, whose test wording never appears in training, hashed words did no better than always giving the most common answer ([TEXT_ENCODERS.md](TEXT_ENCODERS.md)). The best encoder differed by domain. These are synthetic messages built from small phrase lists, not real customers.
   - The older endpoints `/v1/decisions`, `/v1/predict`, `/v1/score`, `/v1/choice`, `/v1/classify`, `/v1/batch` and `/v1/refunds` are legacy: they read fixed customer-support fields (urgency, sentiment, SLA hours) and are kept only for existing callers. Refunds run as the `refund_request` pack like any other domain.
   - Each workflow's world model (`assessment.predicted_outcomes`, `/v1/workflows/{name}/world-model`) shows what tended to follow each action on similar cases. It is a linear model of facts and records, learned from recorded outcomes, which a small neural network replaces only if it clearly beats it on held-out cases; it shows associations, not causes, uses the per-action average unless a case model clearly beat it, and never changes a proposal. It needs outcomes to be recorded: with none, it shows nothing, and the network is tried only from 100 cases. Its false-pass and pattern-finding rates were measured on made-up histories only (`scripts/measure_world_model_noise.py`). Rebuilding it after an outcome is recorded took about 1.3 s at 2,000 cases and 2.3 s at 5,000 on one laptop CPU, without a text encoder; below 500 decided cases that happens inside the next new case's request, from 500 in the background, while the previous model answers. Each server process keeps its own copy, so several processes each rebuild it.
   - Erasing a case (`POST /v1/workflows/{name}/cases/{id}/erase`) removes its content from the case store, the precedents other cases kept, past-case matching, the world model and every stored network of that workflow (their weights are deleted and a new network is trained without it), then rebuilds the database file so no old copy stays in it. That rebuild rewrites the whole file, so on a large database each erasure takes longer; if another connection blocks it, `file_compacted` is false and old copies may remain until the next one. It does not reach copies outside CDM: database backups, logs your own systems keep, or what an outside LLM provider retained of the message when it read it.
   - `assessment.familiarity` marks a case unlike past decided cases by its facts and records, and, with a text encoder on, by its message's meaning. Without an encoder, a familiar-looking case can still be new in what it says.
   - Each workflow starts at autonomy level 0 (shadow). Levels are reported only; no workflow acts without a person.
   - Meaning-based matching of past cases (`CDM_SEMANTIC_PRECEDENTS=1`, which needs a text encoder) is opt-in. Measured on those messages, the most similar past message gave the right answer to a fact 0.52-0.61 of the time with an encoder (mean per domain), against 0.46-0.48 for always giving the most common answer: one message often mixes several facts. It helps a little on synthetic messages and is not shown to help on real ones.

4. **Document Answers Match Words**:
   - Without the LLM for document answers (`CDM_LLM_COGNITION`) and semantic document search (`CDM_SEMANTIC_DOC_SEARCH`), a question finds passages by the words it shares with them, word forms folded ('sandboxed' matches 'sandbox'). A passage that answers in other words can be missed: on CDM's own documents, "Is network access allowed inside the sandbox container?" ranked a passage about Docker access above the one saying `--network none` ([REAL_DATA_CHECK.md](REAL_DATA_CHECK.md)).

5. **External LLM Dependency for General Language Reasoning**:
   - For unstructured open-domain dialogue or freeform text synthesis, CDM-1 uses the tenant's own OpenAI-compatible LLM, or the server's Groq model (`openai/gpt-oss-120b` by default). How well an LLM reads a domain's messages is measured per tenant with `POST /v1/workflows/{name}/llm-check`.
   - In offline environments where no external LLM API or local LLM server is accessible, autonomous plan proposal generation relies on pre-compiled tool schemas and structured cognitive templates.

---

## 2. Runtime and System Constraints

1. **Maximum Payload and Context Windows**:
   - The REST API enforces a global request body limit of **1 MB** (HTTP 413 Payload Too Large).
   - Context narrative text is bounded to **8,192 characters**.
   - Tabular structured features are bounded to **100 key-value pairs**.
   - Candidate actions per decision cycle are bounded to **32 options**.

2. **Concurrency and Storage Model**:
   - Storage backends utilize SQLite with Write-Ahead Logging (WAL) enabled (`api_keys.sqlite`, `api_usage_meter.sqlite`, `cognitive_memory.db`, `agent_runs.sqlite`).
   - SQLite provides excellent single-node crash recovery, ACID transactions, and multi-process read concurrency.
   - In distributed multi-region deployments with thousands of concurrent write-heavy nodes, migration to distributed relational backends (e.g., PostgreSQL / CockroachDB) is recommended.

3. **Sandboxed Tool Execution Isolation**:
   - Sandboxed tools (shell, file I/O, network HTTP) run under strict process isolation, path restriction, and timeout limits.
   - Raw terminal interactive commands (e.g., curses, ncurses, interactive shells like `bash -i` or `vim`) are disallowed by design to prevent hanging execution loops.

4. **Per-Workflow Network Footprint**:
   - CDM loads no pretrained weights. Each workflow's network is small (hashed-word or text-encoder input, one 64-unit hidden layer) and trains on CPU, in a background thread of the server process when it retrains itself; an optional text encoder, if installed, adds its own memory cost.

---

## 3. Security and Deployment Recommendations

1. **Default Credentials and Secret Keys**:
   - In production mode (`CDM_ENV=production`), the application strictly refuses to start if default development keys (`dev_secret_key_...`) or unseeded HMAC signing keys are detected.
   - Operators must generate cryptographically strong keys using `scripts/create_api_key.py`.
   - The rate limit (120 requests a minute unless a key is created with `--rpm`) is counted per tenant, so all of a team's reviewers and systems share it; the playground makes several requests per click. For a team, create keys with a higher `--rpm`. Bulk loading should use `/v1/workflows/{name}/cases/import` (200 cases per request), not one request per case.

2. **Network Perimeter**:
   - While CDM-1 provides authenticated bearer token validation, tenant isolation, and durable rate limiting, deploying behind an enterprise reverse proxy or API Gateway (e.g., NGINX, Cloudflare, AWS ALB) with TLS termination is strongly advised for public-facing deployments.
