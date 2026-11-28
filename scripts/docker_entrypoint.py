#!/usr/bin/env python3
"""Container entrypoint for CDM-1 API server.

Bootstraps an initial API key from CDM_BOOTSTRAP_API_KEY_HASH (if provided)
so production containers can start with a valid pre-hashed credential without
storing plaintext keys in environment variables or images.
"""

import os
import sqlite3
import sys
import time
from pathlib import Path


def bootstrap_api_key() -> None:
    key_hash = os.environ.get("CDM_BOOTSTRAP_API_KEY_HASH", "").strip()
    if not key_hash:
        return

    db_path = os.environ.get("CDM_KEY_DB", "/data/api_keys.sqlite")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)

    # Ensure schema is initialized before inserting the bootstrap key hash
    from api.auth import PersistentApiKeyManager

    PersistentApiKeyManager(db_path=db_path)

    tenant_id = os.environ.get("CDM_BOOTSTRAP_TENANT_ID", "bootstrap_tenant")
    tier = os.environ.get("CDM_BOOTSTRAP_TIER", "enterprise")
    role = os.environ.get("CDM_BOOTSTRAP_ROLE", "approver")
    if role not in ("agent", "approver"):
        role = "approver"
    rpm = int(os.environ.get("CDM_BOOTSTRAP_RPM", "120"))

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO api_keys
                (key_hash, tenant_id, tier, role, rate_limit_rpm, created_at, revoked, label)
            VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (key_hash, tenant_id, tier, role, rpm, time.time(), "bootstrap"),
        )
        conn.commit()


def main() -> None:
    bootstrap_api_key()
    if len(sys.argv) < 2:
        os.execvp("uvicorn", ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"])
    os.execvp(sys.argv[1], sys.argv[1:])


if __name__ == "__main__":
    main()
