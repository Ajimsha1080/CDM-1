"""Cryptographically verifiable, expiring, action-bound approvals for CDM-1.
Replaces legacy string prefix authorization with cryptographic HMAC-SHA256 tokens
strictly binding approval to tenant, user, plan, action, and expiration timestamp.
"""

from typing import Dict, Any, Optional, Tuple
import time
import os
import json
import base64
import hmac
import hashlib
import secrets
import logging
from pydantic import BaseModel, Field

logger = logging.getLogger("cdm.security.approval")

_DEV_EPHEMERAL_HMAC_SECRET: Optional[bytes] = None


def get_hmac_secret() -> bytes:
    """Returns HMAC secret from CDM_HMAC_SECRET env var (>= 32 bytes).
    In production (CDM_ENV != 'development'), refuses to start/operate if unset or < 32 bytes.
    In development (CDM_ENV == 'development'), generates an ephemeral random secret and logs a warning.
    """
    global _DEV_EPHEMERAL_HMAC_SECRET
    secret = os.environ.get("CDM_HMAC_SECRET", "")
    secret_bytes = secret.encode("utf-8") if secret else b""
    if len(secret_bytes) >= 32:
        return secret_bytes

    from cdm.config.env import get_env
    env = get_env()
    if env == "development":
        if _DEV_EPHEMERAL_HMAC_SECRET is None:
            _DEV_EPHEMERAL_HMAC_SECRET = secrets.token_bytes(32)
            logger.warning(
                "CDM_HMAC_SECRET is unset or < 32 bytes in development mode; "
                "generated an ephemeral random HMAC secret for this process."
            )
        return _DEV_EPHEMERAL_HMAC_SECRET

    raise RuntimeError(
        "CRITICAL SECURITY FAILURE: CDM_HMAC_SECRET must be set to at least 32 bytes in production."
    )


def compute_args_hash(arguments: Optional[Dict[str, Any]]) -> str:
    """Computes canonical SHA-256 hash of action arguments."""
    canonical = json.dumps(arguments or {}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ActionApproval(BaseModel):
    """Cryptographically verifiable, expiring, action-bound approval token."""
    tenant_id: str
    user_id: str
    plan_id: str
    action_name: str
    args_hash: str = ""
    expires_at: float
    issued_at: float = Field(default_factory=time.time)
    nonce: str
    signature: str

    def serialize(self) -> str:
        """Serializes token into base64url-encoded string."""
        data = self.model_dump()
        json_bytes = json.dumps(data, sort_keys=True).encode("utf-8")
        return base64.urlsafe_b64encode(json_bytes).decode("ascii")

    @classmethod
    def deserialize(cls, token_str: str) -> "ActionApproval":
        """Deserializes base64url token string into ActionApproval."""
        try:
            json_bytes = base64.urlsafe_b64decode(token_str.encode("ascii"))
            data = json.loads(json_bytes.decode("utf-8"))
            return cls.model_validate(data)
        except Exception as e:
            raise ValueError(f"Invalid approval token encoding: {e}")


def compute_approval_signature(
    tenant_id: str,
    user_id: str,
    plan_id: str,
    action_name: str,
    issued_at: float,
    expires_at: float,
    nonce: str,
    args_hash: str = "",
    secret_key: Optional[bytes] = None,
) -> str:
    """Computes HMAC-SHA256 signature binding approval to tenant, user, plan, action, args_hash, and expiry."""
    key = secret_key or get_hmac_secret()
    payload = f"{tenant_id}:{user_id}:{plan_id}:{action_name}:{args_hash}:{issued_at:.3f}:{expires_at:.3f}:{nonce}"
    return hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def generate_action_approval(
    tenant_id: str,
    user_id: str,
    plan_id: str,
    action_name: str,
    ttl_seconds: float = 300.0,
    arguments: Optional[Dict[str, Any]] = None,
    secret_key: Optional[bytes] = None,
) -> str:
    """Generates and cryptographically signs an expiring action-bound approval token."""
    now = time.time()
    expires_at = now + ttl_seconds
    nonce = secrets.token_hex(16)
    args_hash = compute_args_hash(arguments)
    sig = compute_approval_signature(
        tenant_id=tenant_id,
        user_id=user_id,
        plan_id=plan_id,
        action_name=action_name,
        issued_at=now,
        expires_at=expires_at,
        nonce=nonce,
        args_hash=args_hash,
        secret_key=secret_key,
    )
    token = ActionApproval(
        tenant_id=tenant_id,
        user_id=user_id,
        plan_id=plan_id,
        action_name=action_name,
        args_hash=args_hash,
        expires_at=expires_at,
        issued_at=now,
        nonce=nonce,
        signature=sig,
    )
    return token.serialize()


def verify_action_approval(
    token_str: str,
    expected_tenant_id: Optional[str] = None,
    expected_plan_id: Optional[str] = None,
    expected_action_name: Optional[str] = None,
    expected_arguments: Optional[Dict[str, Any]] = None,
    current_time: Optional[float] = None,
    secret_key: Optional[bytes] = None,
) -> Tuple[bool, Optional[str], Optional[ActionApproval]]:
    """Validates an action approval token:
    1. Deserializes and decodes token.
    2. Validates HMAC-SHA256 signature against secret.
    3. Enforces expiration window (now <= expires_at).
    4. Validates matching tenant, plan, action, and arguments bounds.
    """
    if not token_str:
        return False, "Missing approval token.", None

    try:
        token = ActionApproval.deserialize(token_str)
    except Exception as e:
        return False, f"Malformed approval token: {e}", None

    now = current_time if current_time is not None else time.time()

    # 1. Enforce expiration
    if now > token.expires_at:
        return False, f"Approval token expired at {token.expires_at:.1f} (current time: {now:.1f}).", token

    # 2. Verify cryptographic signature
    expected_sig = compute_approval_signature(
        tenant_id=token.tenant_id,
        user_id=token.user_id,
        plan_id=token.plan_id,
        action_name=token.action_name,
        issued_at=token.issued_at,
        expires_at=token.expires_at,
        nonce=token.nonce,
        args_hash=token.args_hash,
        secret_key=secret_key,
    )
    if not hmac.compare_digest(token.signature, expected_sig):
        return False, "Invalid cryptographic approval signature: signature mismatch or forgery detected.", token

    # 3. Enforce tenant binding
    if expected_tenant_id and token.tenant_id != expected_tenant_id:
        return False, f"Tenant mismatch: token bound to '{token.tenant_id}', expected '{expected_tenant_id}'.", token

    # 4. Enforce plan binding
    if expected_plan_id and token.plan_id != expected_plan_id:
        return False, f"Plan mismatch: token bound to plan '{token.plan_id}', expected '{expected_plan_id}'.", token

    # 5. Enforce action binding
    if expected_action_name and token.action_name != expected_action_name:
        return False, f"Action mismatch: token bound to action '{token.action_name}', expected '{expected_action_name}'.", token

    # 6. Enforce arguments binding
    if expected_arguments is not None:
        expected_ah = compute_args_hash(expected_arguments)
        if not hmac.compare_digest(token.args_hash, expected_ah):
            return False, "Arguments mismatch: token does not match pending action arguments.", token

    return True, None, token
