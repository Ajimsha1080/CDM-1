"""Each tenant's own LLM: address, model and API key, with the key encrypted at rest.

The key is encrypted with AES-256-GCM under CDM_SECRETS_KEY (32 random bytes, base64), which lives only in the
environment or a KMS, never in the database. The tenant id is bound into each encryption, so a row copied to another
tenant does not decrypt. Without CDM_SECRETS_KEY no tenant can save an LLM.

A tenant that has saved an LLM never has its data sent to the server's own LLM: if its LLM cannot be used, the
caller gets TenantLLMUnavailable and works without an LLM.
"""

import base64
import binascii
import os
import secrets
import sqlite3
import threading
import time
from typing import Dict, Optional, Tuple

from pydantic import BaseModel

from cdm.llm.base import BaseLLMProvider, LLMProviderConfig
from cdm.llm.openai_compatible import OpenAICompatibleProvider

SECRETS_KEY_ENV = "CDM_SECRETS_KEY"


class SecretsKeyMissing(RuntimeError):
    """CDM_SECRETS_KEY is not set, so API keys cannot be stored or read."""


class TenantLLMUnavailable(RuntimeError):
    """The tenant has its own LLM, but it cannot be used now. Its data must not go to any other LLM."""


class TenantLLMSettings(BaseModel):
    """What may be shown about a tenant's LLM. The key itself is never returned."""
    api_base: str
    model_name: str
    key_hint: str
    updated_at: float
    updated_by: str


def load_secrets_key() -> Optional[bytes]:
    """The 32-byte key from CDM_SECRETS_KEY, or None if it is not set. A malformed value is an error."""
    raw = os.environ.get(SECRETS_KEY_ENV, "").strip()
    if not raw:
        return None
    try:
        key = base64.b64decode(raw + "=" * (-len(raw) % 4), altchars=b"-_" if ("-" in raw or "_" in raw) else None, validate=True)
    except (binascii.Error, ValueError):
        raise ValueError(f"{SECRETS_KEY_ENV} must be base64. Make one with: python -c \"import secrets,base64;print(base64.b64encode(secrets.token_bytes(32)).decode())\"")
    if len(key) != 32:
        raise ValueError(f"{SECRETS_KEY_ENV} must decode to exactly 32 bytes, not {len(key)}.")
    return key


def _key_hint(api_key: str) -> str:
    return f"…{api_key[-4:]}" if len(api_key) >= 12 else "…"


class TenantLLMStore:
    def __init__(self, db_path: str, secrets_key: Optional[bytes] = None):
        self.db_path = db_path
        self._secrets_key = secrets_key if secrets_key is not None else load_secrets_key()
        self._lock = threading.Lock()
        self._providers: Dict[str, Tuple[float, BaseLLMProvider]] = {}
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS tenant_llm (
                    tenant_id TEXT PRIMARY KEY,
                    api_base TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    key_nonce BLOB NOT NULL,
                    key_ciphertext BLOB NOT NULL,
                    key_hint TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    updated_by TEXT NOT NULL
                )"""
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    @property
    def can_store_keys(self) -> bool:
        return self._secrets_key is not None

    def _cipher(self):
        if self._secrets_key is None:
            raise SecretsKeyMissing(f"{SECRETS_KEY_ENV} is not set, so tenant API keys cannot be stored or read.")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        return AESGCM(self._secrets_key)

    @staticmethod
    def _aad(tenant_id: str) -> bytes:
        return f"cdm-tenant-llm-v1:{tenant_id}".encode("utf-8")

    def save(self, tenant_id: str, api_base: str, model_name: str, api_key: str, updated_by: str) -> TenantLLMSettings:
        """Stores the tenant's LLM. The caller checks the address first (check_endpoint)."""
        cipher = self._cipher()
        nonce = secrets.token_bytes(12)
        ciphertext = cipher.encrypt(nonce, api_key.encode("utf-8"), self._aad(tenant_id))
        now = time.time()
        api_base = api_base.strip().rstrip("/")
        with self._lock, self._connect() as conn:
            conn.execute(
                """INSERT INTO tenant_llm VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(tenant_id) DO UPDATE SET api_base=excluded.api_base, model_name=excluded.model_name,
                   key_nonce=excluded.key_nonce, key_ciphertext=excluded.key_ciphertext, key_hint=excluded.key_hint,
                   updated_at=excluded.updated_at, updated_by=excluded.updated_by""",
                (tenant_id, api_base, model_name, nonce, ciphertext, _key_hint(api_key), now, updated_by),
            )
            self._providers.pop(tenant_id, None)
        return TenantLLMSettings(
            api_base=api_base, model_name=model_name, key_hint=_key_hint(api_key), updated_at=now, updated_by=updated_by
        )

    def _row(self, tenant_id: str) -> Optional[tuple]:
        with self._connect() as conn:
            return conn.execute(
                "SELECT api_base, model_name, key_nonce, key_ciphertext, key_hint, updated_at, updated_by "
                "FROM tenant_llm WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()

    def get(self, tenant_id: str) -> Optional[TenantLLMSettings]:
        row = self._row(tenant_id)
        if row is None:
            return None
        api_base, model_name, _, _, hint, updated_at, updated_by = row
        return TenantLLMSettings(
            api_base=api_base, model_name=model_name, key_hint=hint, updated_at=updated_at, updated_by=updated_by
        )

    def delete(self, tenant_id: str) -> bool:
        with self._lock, self._connect() as conn:
            deleted = conn.execute("DELETE FROM tenant_llm WHERE tenant_id = ?", (tenant_id,)).rowcount > 0
            self._providers.pop(tenant_id, None)
        return deleted

    def provider_for(self, tenant_id: str) -> Optional[BaseLLMProvider]:
        """The tenant's own LLM, or None if it has not saved one (the server's LLM then applies).

        Raises TenantLLMUnavailable if it has saved one that cannot be used.
        """
        row = self._row(tenant_id)
        if row is None:
            return None
        api_base, model_name, nonce, ciphertext, _, updated_at, _ = row
        cached = self._providers.get(tenant_id)
        if cached is not None and cached[0] == updated_at:
            return cached[1]
        try:
            api_key = self._cipher().decrypt(nonce, ciphertext, self._aad(tenant_id)).decode("utf-8")
            provider = OpenAICompatibleProvider(
                LLMProviderConfig(provider_type="openai_compatible", model_name=model_name, api_key=api_key, api_base=api_base)
            )
        except Exception as e:
            # Never name the key; the type is enough to tell a missing secret from a blocked address
            raise TenantLLMUnavailable(f"This tenant's own LLM cannot be used: {type(e).__name__}: {e}") from None
        with self._lock:
            self._providers[tenant_id] = (updated_at, provider)
        return provider
