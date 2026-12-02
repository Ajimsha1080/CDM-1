"""Pytest session configuration for CDM-1."""

import os
import secrets
import tempfile

import pytest

# Set before anything is imported, so test records never mix with real ones
_DATA_DIR = tempfile.TemporaryDirectory(prefix="cdm_tests_", ignore_cleanup_errors=True)
os.environ["CDM_DATA_DIR"] = _DATA_DIR.name
for _name in ("CDM_AUDIT_DIR", "CDM_KEY_DB", "CDM_METER_DB", "CDM_MEMORY_DB", "CDM_AGENT_DB", "CDM_SANDBOX_ROOT"):
    os.environ.pop(_name, None)


@pytest.fixture(scope="session", autouse=True)
def _configure_test_hmac_secret():
    """Provide a session-scoped test HMAC secret via environment variable when not already set."""
    if not os.environ.get("CDM_HMAC_SECRET"):
        os.environ["CDM_HMAC_SECRET"] = secrets.token_hex(32)


@pytest.fixture(scope="session", autouse=True)
def _register_throwaway_api_key():
    """The API refuses to start in production mode without a registered key, so the empty test store gets a random one."""
    from api.auth import PersistentApiKeyManager

    PersistentApiKeyManager().register_key(secrets.token_hex(32), "tenant_test_bootstrap", label="test bootstrap")
