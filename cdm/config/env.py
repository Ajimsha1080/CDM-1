"""Unified environment configuration helpers for CDM-1.
Unset CDM_ENV strictly defaults to 'production'.
"""

import os
from typing import List


def get_env() -> str:
    """Returns normalized runtime environment ('production' or 'development').
    Unset CDM_ENV defaults to 'production'.
    """
    raw = os.environ.get("CDM_ENV", "").strip().lower()
    if raw in ("dev", "development"):
        return "development"
    if raw in ("prod", "production", ""):
        return "production"
    return raw


def is_production_env() -> bool:
    """Returns True if running in production mode."""
    return (get_env() == "production") or (
        os.environ.get("CDM_PRODUCTION_MODE", "").strip().lower() in ("1", "true", "yes")
    )


def get_cors_origins() -> List[str]:
    """Returns allowed CORS origins from CDM_CORS_ORIGINS.
    In development, defaults to http://localhost:3000 and http://127.0.0.1:3000.
    Never returns '*' with credentials.
    """
    raw = os.environ.get("CDM_CORS_ORIGINS", "").strip()
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
        return origins
    if get_env() == "development":
        return ["http://localhost:3000", "http://127.0.0.1:3000"]
    return []
