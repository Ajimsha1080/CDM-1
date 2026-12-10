"""Bring-your-own LLM: a tenant saves, checks and removes its own OpenAI-compatible model."""

import ipaddress
import time
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse

import requests
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from cdm.llm.base import LLMMessage, LLMProviderConfig
from cdm.llm.openai_compatible import OpenAICompatibleProvider, check_endpoint
from cdm.llm.tenant_llm import SecretsKeyMissing, TenantLLMSettings, TenantLLMStore, TenantLLMUnavailable


class TenantLLMRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api_base: str = Field(..., min_length=8, max_length=512, description="e.g. https://api.openai.com/v1")
    model_name: str = Field(..., min_length=1, max_length=200, description="e.g. gpt-4.1-mini")
    api_key: str = Field(..., min_length=1, max_length=4096, description="Stored encrypted; never returned")


class TenantLLMStatus(BaseModel):
    configured: bool
    settings: Optional[TenantLLMSettings] = None
    can_store_keys: bool
    # Where this tenant's case messages are sent to be read, in plain words, and whether that is an outside service
    messages_go_to: Optional[str] = None
    outside_service: Optional[bool] = None


def is_outside(api_base: Optional[str]) -> bool:
    """False only for this machine or a private network address; any other host, or none, counts as outside."""
    host = (urlparse(api_base or "").hostname or "").lower()
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
        return False
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return True
    return not (ip.is_private or ip.is_loopback)


def where_messages_go(settings: Optional[TenantLLMSettings], server: Dict[str, Any]) -> Dict[str, Any]:
    """In plain words: which LLM reads this tenant's messages. server: the server LLM's kind, model and address."""
    if settings is not None:
        outside = is_outside(settings.api_base)
        return {
            "messages_go_to": f"Your own LLM: {settings.model_name} at {settings.api_base}"
            + (", an outside service you chose." if outside else ", on your own network.")
            + " Nothing goes to the server's LLM.",
            "outside_service": outside,
        }
    kind = server.get("kind")
    if kind == "groq":
        return {
            "messages_go_to": f"The server's LLM: Groq ({server.get('model') or 'unknown model'}) at "
            f"{server.get('address') or 'its API'}, an outside service. To keep messages with a provider you choose, "
            "add your own LLM.",
            "outside_service": True,
        }
    if kind == "none":
        return {
            "messages_go_to": "No LLM: the server has none and you have not added one. Messages stay on the server; "
            "facts come only from what you send and from your reviewers.",
            "outside_service": False,
        }
    if kind == "mock":
        return {
            "messages_go_to": "The server's scripted test LLM, not for real use. Messages stay on the server.",
            "outside_service": False,
        }
    return {"messages_go_to": "Unknown: the server could not say which LLM it uses.", "outside_service": None}


class TenantLLMCheck(BaseModel):
    ok: bool
    model_name: str
    latency_ms: float
    error: Optional[str] = None


def build_tenant_llm_router(
    authenticate: Callable[..., Dict[str, Any]], store: TenantLLMStore,
    describe_server_llm: Callable[[], Dict[str, Any]] = lambda: {"kind": "unknown"},
) -> APIRouter:
    router = APIRouter(prefix="/v1/tenant/llm", tags=["Tenant LLM"])

    def status_of(settings: Optional[TenantLLMSettings], can_store_keys: bool) -> TenantLLMStatus:
        return TenantLLMStatus(
            configured=settings is not None, settings=settings, can_store_keys=can_store_keys,
            **where_messages_go(settings, describe_server_llm()),
        )

    def require_approver(tenant: Dict[str, Any]) -> None:
        if tenant.get("role", "agent") != "approver":
            raise HTTPException(status_code=403, detail="Only keys with 'approver' role may change the tenant's LLM.")

    @router.get("", response_model=TenantLLMStatus)
    def get_tenant_llm(tenant: Dict[str, Any] = Depends(authenticate)):
        """Which LLM this tenant uses. The API key is never returned, only its last characters."""
        return status_of(store.get(tenant["tenant_id"]), store.can_store_keys)

    @router.put("", response_model=TenantLLMStatus)
    def set_tenant_llm(req: TenantLLMRequest, tenant: Dict[str, Any] = Depends(authenticate)):
        """Saves the tenant's own LLM. From then on its data goes only to this LLM, never to the server's."""
        require_approver(tenant)
        try:
            check_endpoint(req.api_base)
        except (ValueError, PermissionError) as e:
            raise HTTPException(status_code=422, detail=str(e))
        try:
            settings = store.save(
                tenant["tenant_id"], req.api_base, req.model_name.strip(), req.api_key.strip(),
                updated_by=f"key:{tenant.get('key_id', 'unknown')}",
            )
        except SecretsKeyMissing as e:
            raise HTTPException(status_code=503, detail=str(e))
        return status_of(settings, True)

    @router.delete("", response_model=TenantLLMStatus)
    def delete_tenant_llm(tenant: Dict[str, Any] = Depends(authenticate)):
        """Removes the tenant's LLM and its stored key. The server's LLM, if any, applies again."""
        require_approver(tenant)
        if not store.delete(tenant["tenant_id"]):
            raise HTTPException(status_code=404, detail="This tenant has no LLM of its own.")
        return status_of(None, store.can_store_keys)

    @router.post("/check", response_model=TenantLLMCheck)
    def check_tenant_llm(tenant: Dict[str, Any] = Depends(authenticate)):
        """Sends one short message to the tenant's saved LLM to show that address, model and key work."""
        require_approver(tenant)
        settings = store.get(tenant["tenant_id"])
        if settings is None:
            raise HTTPException(status_code=404, detail="This tenant has no LLM of its own.")
        started = time.perf_counter()
        try:
            provider = store.provider_for(tenant["tenant_id"])
            # Small limits: this is a connectivity check, not a task
            probe = OpenAICompatibleProvider(
                LLMProviderConfig(
                    provider_type="openai_compatible", model_name=settings.model_name, api_base=settings.api_base,
                    api_key=provider.api_key, max_output_tokens=1024, max_retries=0, timeout_seconds=30.0,
                )
            )
            probe.complete([LLMMessage(role="user", content="Reply with the single word: ok")], tenant_id=tenant["tenant_id"])
            error = None
        except (TenantLLMUnavailable, RuntimeError, ValueError, PermissionError, requests.RequestException) as e:
            error = str(e)[:500]
        return TenantLLMCheck(
            ok=error is None, model_name=settings.model_name,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 1), error=error,
        )

    return router
