"""Regression tests for Part 5: API Exposure, CORS, Env Helpers, Diagnostics Auth, Atomic Batch Limits."""

import os
import pytest
from fastapi.testclient import TestClient

from cdm.config.env import get_env, get_cors_origins
from api.main import app, KEY_MANAGER


def test_get_env_unset_means_production(monkeypatch):
    monkeypatch.delenv("CDM_ENV", raising=False)
    assert get_env() == "production"
    assert get_cors_origins() == []

    monkeypatch.setenv("CDM_ENV", "development")
    assert get_env() == "development"
    assert get_cors_origins() == ["http://localhost:3000", "http://127.0.0.1:3000"]

    monkeypatch.setenv("CDM_CORS_ORIGINS", "*,https://app.example.com")
    assert get_cors_origins() == ["https://app.example.com"]


def test_dev_key_404_when_env_unset_and_evil_origin_403(monkeypatch):
    KEY_MANAGER.register_key("cdm_exp_key_1", "tenant_exp", tier="standard", rate_limit_rpm=100)
    with TestClient(app) as client:
        # Unset CDM_ENV -> production -> 404
        monkeypatch.delenv("CDM_ENV", raising=False)
        r_prod = client.get("/v1/dev/default-key")
        assert r_prod.status_code == 404

        # Development + evil Origin -> 403 and no Access-Control-Allow-Origin
        monkeypatch.setenv("CDM_ENV", "development")
        r_evil = client.get("/v1/dev/default-key", headers={"Origin": "https://evil.attacker.com"})
        assert r_evil.status_code == 403
        assert "access-control-allow-origin" not in {k.lower(): v for k, v in r_evil.headers.items()}

        # Development + allowed Origin -> 200 and reuses one key
        r_ok1 = client.get("/v1/dev/default-key", headers={"Origin": "http://localhost:3000"})
        r_ok2 = client.get("/v1/dev/default-key", headers={"Origin": "http://localhost:3000"})
        assert r_ok1.status_code == 200
        assert r_ok2.status_code == 200
        assert r_ok1.json()["api_key"] == r_ok2.json()["api_key"]


def test_diagnostics_requires_auth_and_hides_paths():
    key = "cdm_diag_key_12345"
    KEY_MANAGER.register_key(key, "tenant_diag", tier="standard", rate_limit_rpm=100)
    with TestClient(app) as client:
        r_unauth = client.get("/v1/diagnostics")
        assert r_unauth.status_code == 401

        r_auth = client.get("/v1/diagnostics", headers={"Authorization": f"Bearer {key}"})
        assert r_auth.status_code == 200
        body = r_auth.json()
        assert "model_path" not in body["model"]
        assert "load_error" not in body["model"]
        assert "data_dir" not in body["environment"]


def test_batch_over_limit_returns_429_and_limit_bounds():
    key = "cdm_batch_limit_key_123"
    KEY_MANAGER.register_key(key, "tenant_batch_lim", tier="standard", rate_limit_rpm=3)
    headers = {"Authorization": f"Bearer {key}"}
    with TestClient(app) as client:
        # limit param > 200 -> 422
        r_lim = client.get("/v1/agent/runs?limit=201", headers=headers)
        assert r_lim.status_code == 422

        # Batch of 4 items on a 3 RPM tenant -> 429 Too Many Requests
        r_batch = client.post(
            "/v1/batch",
            json={
                "requests": [
                    {"text": "item 1", "task": "binary"},
                    {"text": "item 2", "task": "binary"},
                    {"text": "item 3", "task": "binary"},
                    {"text": "item 4", "task": "binary"},
                ]
            },
            headers=headers,
        )
        assert r_batch.status_code == 429
