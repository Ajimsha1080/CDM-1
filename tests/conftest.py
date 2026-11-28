"""Pytest session configuration for CDM-1."""

import os
import secrets
import pytest


@pytest.fixture(scope="session", autouse=True)
def _configure_test_hmac_secret():
    """Provide a session-scoped test HMAC secret via environment variable when not already set."""
    if not os.environ.get("CDM_HMAC_SECRET"):
        os.environ["CDM_HMAC_SECRET"] = secrets.token_hex(32)
