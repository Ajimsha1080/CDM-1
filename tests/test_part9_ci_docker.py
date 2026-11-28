"""Regression tests for Part 9: CI, Docker bootstrap, and dependency pins."""

import hashlib
import os
import sqlite3
from pathlib import Path

from scripts.docker_entrypoint import bootstrap_api_key


def test_docker_entrypoint_bootstraps_api_key_idempotently(tmp_path, monkeypatch):
    db_path = tmp_path / "api_keys.sqlite"
    raw_key = "cdm_test_bootstrap_key_123456"
    key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

    monkeypatch.setenv("CDM_KEY_DB", str(db_path))
    monkeypatch.setenv("CDM_BOOTSTRAP_API_KEY_HASH", key_hash)
    monkeypatch.setenv("CDM_BOOTSTRAP_TENANT_ID", "prod_tenant")
    monkeypatch.setenv("CDM_BOOTSTRAP_ROLE", "approver")

    bootstrap_api_key()
    bootstrap_api_key()  # Idempotent second call

    with sqlite3.connect(str(db_path)) as conn:
        rows = conn.execute(
            "SELECT key_hash, tenant_id, role, revoked FROM api_keys"
        ).fetchall()

    assert len(rows) == 1
    assert rows[0] == (key_hash, "prod_tenant", "approver", 0)


def test_ci_uses_bearer_auth_and_lfs_checkout():
    ci_text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "Authorization: Bearer $RAW_KEY" in ci_text
    assert "X-API-Key:" not in ci_text
    assert "lfs: true" in ci_text


def test_dockerfile_caches_backbone_and_sets_entrypoint():
    dockerfile_text = Path("Dockerfile").read_text(encoding="utf-8")
    assert "scripts/cache_backbone.py" in dockerfile_text
    assert "scripts/docker_entrypoint.py" in dockerfile_text
    assert "ENTRYPOINT" in dockerfile_text

    compose_text = Path("docker-compose.yml").read_text(encoding="utf-8")
    assert "CDM_BOOTSTRAP_API_KEY_HASH" in compose_text
    assert "CDM_HMAC_SECRET" in compose_text
