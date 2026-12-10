# CDM-1 — Production Multi-Stage Container

# Stage 1: Build stage with compiler toolchain
FROM python:3.11-slim AS builder

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-lock.txt ./
RUN pip install --no-cache-dir --user -r requirements-lock.txt

# The text encoder, so the server reads messages by meaning (memory, past cases, networks, world model).
# Pinned to one exact version and checked against its file hashes: a changed model is never used silently.
# To build without it, pass --build-arg TEXT_ENCODER= and the server reads hashed words.
ARG TEXT_ENCODER=sentence-transformers/all-MiniLM-L6-v2
ARG TEXT_ENCODER_REVISION=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
ARG TEXT_ENCODER_WEIGHTS_SHA256=53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db
ARG TEXT_ENCODER_TOKENIZER_SHA256=be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037
RUN mkdir -p /build/text-encoder && if [ -n "$TEXT_ENCODER" ]; then         python -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir='/build/text-encoder', allow_patterns=['config.json', 'model.safetensors', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'vocab.txt'])" "$TEXT_ENCODER" "$TEXT_ENCODER_REVISION"         && rm -rf /build/text-encoder/.cache         && echo "$TEXT_ENCODER_WEIGHTS_SHA256  /build/text-encoder/model.safetensors" | sha256sum -c -         && echo "$TEXT_ENCODER_TOKENIZER_SHA256  /build/text-encoder/tokenizer.json" | sha256sum -c - ;     fi

# Stage 2: Minimal hardened runtime image (no build tools, non-root user)
FROM python:3.11-slim AS runtime

# Create dedicated non-root application user and group
RUN groupadd -r -g 10001 cdmuser && \
    useradd -r -u 10001 -g cdmuser -d /app -s /sbin/nologin cdmuser

WORKDIR /app

# Copy installed python dependencies from builder
COPY --from=builder /root/.local /home/cdmuser/.local

# The pinned text encoder. Its folder names model and version, and networks record that name, so a network is never
# scored with a different encoder than the one it learned from. Set CDM_TEXT_ENCODER= (empty) to turn it off.
ARG TEXT_ENCODER_DIR=/opt/text-encoders/all-MiniLM-L6-v2@1110a243
COPY --from=builder /build/text-encoder ${TEXT_ENCODER_DIR}
ENV CDM_TEXT_ENCODER=${TEXT_ENCODER_DIR}

# Ensure path includes user site-packages
ENV PATH=/home/cdmuser/.local/bin:$PATH \
    PYTHONUSERBASE=/home/cdmuser/.local \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CDM_ENV=production \
    PORT=8000

# Copy application source code
COPY cdm/ ./cdm/
COPY sdk/ ./sdk/
COPY api/ ./api/
COPY scripts/docker_entrypoint.py ./scripts/docker_entrypoint.py

ENV HF_HOME=/home/cdmuser/.cache/huggingface

# Prepare directories and assign permissions to non-root user
RUN mkdir -p /app/experiments /data /home/cdmuser/.cache/huggingface \
    && chown -R cdmuser:cdmuser /app /data /home/cdmuser

USER cdmuser

EXPOSE 8000

# Python-native healthcheck without external curl or build tools
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/v1/health')" || exit 1

ENTRYPOINT ["python", "scripts/docker_entrypoint.py"]
# Run API server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
