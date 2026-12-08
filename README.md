# CDM-1 — Neuro-Symbolic Cognitive Decision Model
### Production-Hardened Cognitive Engine & Deterministic Safety Governor for Autonomous Agents

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/Release-v0.1.0--alpha-orange.svg" alt="Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.12+-EE4C2C.svg" alt="Framework"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.12%20%7C%203.14-blue.svg" alt="Python">
  <a href="https://github.com/cdm-project/cdm-1/actions/workflows/ci.yml"><img src="https://github.com/cdm-project/cdm-1/actions/workflows/ci.yml/badge.svg" alt="CDM-1 CI"></a>
  <img src="https://img.shields.io/badge/API-OpenAI%20%26%20Claude%20Drop--In-purple.svg" alt="Compatibility">
</p>

<p align="center">
  <strong>CDM-1</strong> is an open-source <strong>Neuro-Symbolic Cognitive Decision Architecture</strong> engineered for enterprise reliability. CDM-1 is a decision engine for any domain: each business brings its own data, its own rules (as a <strong>domain pack</strong>) and its own LLM, and CDM-1 adds deterministic policy gating, memory of past decisions, measured trust, human approval and a signed audit trail. Its API also speaks the OpenAI and Claude request formats.
</p>

<p align="center">
  <a href="#-quickstart-60-seconds">Quickstart</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-api-compatibility-openai--claude-request-formats">API Compatibility</a> •
  <a href="#-system-architecture">Architecture</a> •
  <a href="#-developer-playground-ui">Playground UI</a> •
  <a href="#-benchmarks">Benchmarks</a>
</p>

---

## ⚡ Why CDM-1?

Enterprises cannot deploy unconstrained LLMs into production environments where a single hallucination causes financial loss, security breaches, or regulatory non-compliance. Prompt engineering and system prompts are easily bypassed by prompt injection and model drift.

| Capability | Standard Generative LLM (GPT-4 / Claude) | CDM-1 Cognitive Architecture |
| :--- | :--- | :--- |
| **Who decides** | The model's text output | **Rules, policy and a person decide**; the LLM only reads messages and proposes, and its answers count only with a quote from the message |
| **Safety & Policy Gating** | Soft linguistic prompts (Bypassable) | **🛡️ Hard Mathematical Logit Masking ($-\infty$)** |
| **Future Simulation** | Guesswork based on next-token prediction | **🔮 Action-Conditioned Predictive Network** ($P(\text{success})$, $T_{\text{res}}$) |
| **LLM Choice & Cost** | One vendor's model and price | **🔑 Bring your own LLM** per tenant (any OpenAI-compatible API, including a model in your own network); the engine itself, rules and memory run on your servers |
| **Data Privacy** | Every message goes to the vendor | **🔒 A tenant's data goes only to the LLM it chose**; with a model inside your network nothing leaves it. Without an LLM, rules, memory and people still work |
| **Audit Trails** | Unpredictable, untracked text output | **✍️ Tamper-evident HMAC-SHA256 Cryptographic Signatures** |
| **Domains** | One prompt per use case | **🧩 Domain packs**: define questions, records, policy, actions and rules as data, no code |
| **Trust** | Assumed | **📏 Earned**: each workflow starts in shadow mode and moves up only on measured agreement with reviewers |

---

## 🚀 Key Features

* **🧩 Domain Packs for Any Domain**: a business defines its own workflow (questions, records, policy, actions, rules) as JSON at `/v1/workflows/{name}`. Every domain gets the same protections: attack-looking messages go to a person, LLM answers need a real quote, and every proposal waits for a person's decision. See [docs/WORKFLOWS.md](docs/WORKFLOWS.md).
* **🔑 Bring Your Own LLM**: each tenant saves its own OpenAI-compatible model and key (`/v1/tenant/llm`); keys are encrypted at rest, and a tenant's data never falls back to the server's LLM. `POST /v1/workflows/{name}/llm-check` measures that LLM on the tenant's own labelled messages.
* **📏 Earned Autonomy & Learning from Outcomes**: agreement with reviewers, reviewer-confirmed AI answers and the LLM check decide whether a workflow is in shadow, suggest or auto-eligible mode (reported only: nothing acts alone). Recorded outcomes show what tended to happen after each action, and decided cases export as training data.
* **🧠 Neural Decision Model (customer support)**: ModernBERT-base (frozen) with a trained ~9M-parameter fusion and decision head, 158M parameters in all, trained on a small, mostly synthetic customer-support set. When a caller names a domain it was not trained on, it steps aside (`out_of_domain`) and rules, memory and a person decide; domain packs do not use it. Weights are not in this repository; without them a deterministic rule fallback runs in development.
* **🧩 General Neural Network per Workflow (shadow)**: one design for any domain. It reads the message, facts and action names as text, trains on a workflow's own decided cases, and is measured on recent cases it never saw, next to the rules. It runs in shadow only: its scores are shown and measured, never used to decide.
* **🛡️ Deterministic Policy Gating**: Hard candidate logit masking and explicit tool/argument policy checks prevent prohibited actions from being selected or executed.
* **🔮 Action-Conditioned Predictive Simulation**: Simulates future environment states *before* committing an action, estimating resolution time ($T_{\text{res}}$) and success probability ($P(\text{success})$).
* **🔌 OpenAI & Claude Request Formats**: `/v1/chat/completions` and `/v1/messages` with SSE streaming. Answers come from CDM's own pipeline (phrased by the tenant's LLM when one is enabled); it is not a general-purpose chat model.
* **📚 Enterprise Document Intelligence (RAG)**: Built-in local parser and hybrid vector retriever for `.pdf`, `.docx`, `.txt`, `.md`, and `.csv` files with cryptographic citation tracking.
* **💾 Multi-Tier Cognitive Memory**: SQLite-backed episodic history, semantic domain rules, procedural standard operating procedures (SOPs), and real-time world state tracking ($S_{t+1} = T(S_t, A_t)$).
* **👤 Human-in-the-Loop Execution Engine**: Autonomous agent loops automatically pause high-risk actions (e.g. monetary transfers > $500 or production reboots) for managerial sign-off.
* **🖥️ Visual Developer Playground**: Complete Next.js 16 + React 19 visual interface for interactive decision exploration, cognitive tracing, and audit verification.

---

## 🏗️ System Architecture

CDM-1 coordinates a strict **4-Layer Neuro-Symbolic Control Loop**:

```
 ┌─────────────────────────────────────────────────────────────┐
 │ Layer 1: Foundation Model Layer (Optional / Untrusted)      │
 │ • Tenant's own LLM, else the server's Groq model, or none   │
 │ • Output: Proposed Action {tool, args, reason}              │
 └──────────────────────────────┬──────────────────────────────┘
                                │ Proposed Action
                                ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ Layer 3: Decision & Planning Engine (Deterministic Gate)    │
 │ • Hard Prohibited Rules (Blocks destructive commands)       │
 │ • Dynamic Preconditions & SLA Constraint Verification       │
 │ • Neural Scorer Risk Signal (158M parameters when weights loaded)  │
 │ • Output: ALLOW | REQUIRE_HUMAN_APPROVAL | BLOCK            │
 └──────────────────────────────┬──────────────────────────────┘
                                │ Allowed / Approved Action
                                ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ Layer 4: Execution & Feedback (Sandboxed Tools & Verifiers) │
 │ • Sandboxed Tools (Shell, File I/O, Allowlisted HTTP)       │
 │ • Ground-Truth Outcome Verifier (file exists, tests pass)   │
 │ • Tamper-Evident HMAC-SHA256 Signed Audit Trail             │
 └──────────────────────────────┬──────────────────────────────┘
                                │ Execution & Verification Result
                                ▼
 ┌─────────────────────────────────────────────────────────────┐
 │ Layer 2: CDM Cognitive Engine (Memory & Relational State)   │
 │ • Episodic Memory (Records actions, outcomes, rewards)      │
 │ • Relational World State Tracking: S_{t+1} = T(S_t, A_t)    │
 │ • Semantic Rules & Procedural Standard Operating Procedures │
 └─────────────────────────────────────────────────────────────┘
```

---

## ⚡ Quickstart (60 Seconds)

### 1. Clone & Install
```bash
git clone https://github.com/cdm-project/cdm-1.git
cd cdm-1

# Install locked production dependencies
pip install -r requirements.txt
pip install -e .
```

### 2. Verify System Health
```bash
python -m pytest -q -p no:cacheprovider -m "not requires_docker and not requires_weights"
```

### 3. Launch Developer Playground (One Command)
Starts the FastAPI backend (`http://localhost:8000`) and the Next.js visual dashboard (`http://localhost:3000`):

```bash
# On Linux / macOS
python scripts/start_playground.py

# On Windows
start_playground.bat
```

Open **[http://localhost:3000](http://localhost:3000)** in your browser!

---

## 🔌 API Compatibility (OpenAI & Claude Request Formats)

Existing OpenAI or Claude client code can call CDM-1 by changing the `base_url`. The answers come from CDM-1's decision pipeline, not from a general chat model:

### Use with the Official `openai` Python SDK
```python
from openai import OpenAI

# Point directly to your local CDM-1 engine!
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="cdm_dev_default"  # Handled automatically in local dev
)

completion = client.chat.completions.create(
    model="cdm-1",
    messages=[
        {"role": "system", "content": "You are a reliable operational assistant."},
        {"role": "user", "content": "Our payment gateway is throwing 504 errors under peak load. What is the optimal response?"}
    ],
    stream=True
)

for chunk in completion:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Use with the Official `anthropic` Claude Format
```bash
curl -X POST "http://localhost:8000/v1/messages" \
  -H "Authorization: Bearer cdm_dev_default" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cdm-1",
    "messages": [
      {"role": "user", "content": "Evaluate risk for $125,000 wire transfer to new supplier."}
    ]
  }'
```

---

## 🖥️ Developer Playground UI

The included Next.js playground gives operators a no-code visual interface:

1. **Dashboard (`/`)**: Real-time telemetry, inference latency monitor, and production health probes.
2. **Cognitive Q&A (`/chat`)**: Natural language operational dialogue with evidence citations and uncertainty intervals.
3. **Cognitive Loop (`/cognitive`)**: Real-time visualization of multi-step planning, state transitions, and adaptation.
4. **Decision Explorer (`/decisions`)**: Test tabular JSON features, action candidate rankings, and prohibited constraints.
5. **Memory Store (`/memory`)**:
   * **Episodic**: Past action-reward history.
   * **Rules**: Active business logic and policy constraints.
   * **Procedural**: Multi-step Standard Operating Procedures (SOPs).
   * **Documents**: Drag-and-drop document ingestion (`.pdf`, `.docx`, `.txt`) into vector memory.
6. **Agent Runs (`/agent`)**: Autonomous agent control loops with human-in-the-loop approval buttons and cryptographic HMAC verification.

---

## 📊 Benchmarks & Rigorous Evaluation

> **Note**: Training and evaluation datasets in `research/datasets/` are synthetic, and pretrained model weights (`model.safetensors`) are not included in this git repository. Run `python scripts/check_leakage.py` to audit dataset splits and `python research/benchmarks/compare_engines.py` to reproduce engine comparisons locally with sample sizes and 95% bootstrap confidence intervals.

---

## 🔒 Security & Cryptographic Provenance

Every decision, tool call, and policy evaluation produced by CDM-1 is hashed and signed using **HMAC-SHA256**:

* **Tamper-Evident Audit Trails**: Logs cannot be modified or retroactively altered without invalidating signatures.
* **Deterministic Sandboxing**: Shell and file tools are strictly jailed with execution timeouts, memory caps, and forbidden command registries.
* **Security Contact**: Report any vulnerabilities responsibly to `security-cdm@proton.me` per our [SECURITY.md](SECURITY.md).

---

## 🤝 Contributing

We welcome community contributions! Please check out:
* [CONTRIBUTING.md](CONTRIBUTING.md) for pull request guidelines and coding conventions.
* [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community standards.
* [LICENSE](LICENSE) — Licensed under the **Apache License, Version 2.0**.

---

<p align="center">
  Built with ❤️ for enterprise reliability and open-source intelligence.
</p>
