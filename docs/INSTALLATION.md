# CDM-1 Dependency and Installation Guide

## 1. System Requirements

### Hardware Requirements
- **CPU**: x86_64 or ARM64 architecture with AVX2 instruction support. Minimum 4 physical cores recommended.
- **RAM**: Minimum 8 GB system RAM.
- **Disk Space**: ~500 MB.
- **GPU**: not needed. The per-workflow networks are small and train on CPU.

### Software Environment
- **Operating System**: Linux (Ubuntu 22.04+ / Debian 12+), macOS (13+ Ventura / 14+ Sonoma), or Windows 10/11 (PowerShell 7+ / WSL2).
- **Python Version**: Python 3.10 to Python 3.14 (Verified on Python 3.14.0).
- **C Compiler**: Standard C build essentials (optional, only for building specific C extensions).

---

## 2. Installation Procedures

### Step 1: Clone Repository & Set Up Virtual Environment

```bash
# Clone the repository
git clone https://github.com/Ajimsha1080/CDM-1.git
cd CDM-1

# Create an isolated Python virtual environment
python -m venv .venv

# Activate the virtual environment
# On Linux/macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Windows (Command Prompt):
.venv\Scripts\activate.bat
```

### Step 2: Install Core Dependencies

#### Option A: Exact Pinned Dependencies (Recommended for Production)
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements-lock.txt
```

#### Option B: Standard Dependency Ranges (Recommended for Development)
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Verify Environment Consistency
Confirm all package requirements are satisfied without conflicts:
```bash
python -m pip check
# Expected output: No broken requirements found.

python -m compileall -q .
# Expected output: (silent, exit code 0)
```

---

## 3. No Model Download

CDM ships no pretrained network, so there are no weights to download. The decision core is rules; each workflow
trains its own small network from its decided cases (`POST /v1/workflows/{name}/neural/train`).

### A text encoder, to match text by meaning

**The Docker image includes one and turns it on:** `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision
`1110a243` and checked against its file hashes when the image is built. To build without it, pass
`--build-arg TEXT_ENCODER=`; to turn it off in a running container, set `CDM_TEXT_ENCODER=` (empty).

Outside Docker it is off unless you name one; CDM then compares texts by their words (hashed words). To compare them
by meaning, name a Hugging Face encoder:

```bash
export CDM_TEXT_ENCODER=sentence-transformers/all-MiniLM-L6-v2   # 22.7M parameters, about 10 ms per text on CPU
export CDM_TEXT_ENCODER_DOWNLOAD=1                               # once, to fetch it; otherwise local files only
```

It is then used for memory search, by the per-workflow networks trained after it loads, and, if you also set them,
for `CDM_SEMANTIC_PRECEDENTS=1` (past cases) and `CDM_SEMANTIC_DOC_SEARCH=1` (documents). `GET /v1/diagnostics`
shows `model.text_encoder`: the model, or why it did not load (the server then keeps using hashed words).

Which encoder is best depends on the domain. On AI-made messages of three domains ([TEXT_ENCODERS.md](TEXT_ENCODERS.md)),
MiniLM did best on loan messages and ModernBERT-base (149M, ten times slower) on access requests, with refunds a tie.
Before turning one on, measure it on your own reviewed cases:

```bash
python scripts/export_reviewed_facts.py --workflow loan_hardship --output reviewed.jsonl
# split it into older (train) and newer (test) cases, then:
python scripts/measure_text_encoders.py --train train.jsonl --test test.jsonl --out my_encoders.md
```

### An LLM for answers from documents

Workflows and agent runs use a tenant's own LLM, or the server's (`GROQ_API_KEY`), whenever one is set. Answers from
`/v1/cognitive/process` use one only when this is also set:

```bash
export CDM_LLM_COGNITION=1   # the LLM reads questions and phrases answers from the documents found
```

Without it, an answer quotes the most relevant passage of the tenant's documents as it is, or says nothing was found.

---

## 4. Verification and Automated Testing

Execute the test suite to verify full functionality:

```bash
# Verify test collection
pytest --collect-only -q

# Execute standard test suite (zero skips required)
pytest -rs --strict-markers -m "not requires_docker" --junitxml=test-results.xml

# Enforce zero-skips gate
python scripts/check_no_skips.py test-results.xml
```

---

## 5. Starting the Service

### Development Mode
```bash
export CDM_ENV=development
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Production Mode
```bash
export CDM_ENV=production
export CDM_HMAC_SECRET=<at least 32 bytes, from your secret store>
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Verify operational health:
```bash
# Liveness probe
curl -s http://localhost:8000/v1/health

# Readiness probe
curl -s http://localhost:8000/v1/ready
```
