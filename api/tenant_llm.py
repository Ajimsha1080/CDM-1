"""Bring-your-own LLM: a tenant saves, checks and removes its own OpenAI-compatible model."""

import time
from typing import Any, Callable, Dict, Optional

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


class TenantLLMCheck(BaseModel):
    ok: bool
    model_name: str
    latency_ms: float
    error: Optional[str] = None


def build_tenant_llm_router(authenticate: Callable[..., Dict[str, Any]], store: TenantLLMStore) -> APIRouter:
    router = APIRouter(prefix="/v1/tenant/llm", tags=["Tenant LLM"])

    def require_approver(tenant: Dict[str, Any]) -> None:
        if tenant.get("role", "agent") != "approver":
            raise HTTPException(status_code=403, detail="Only keys with 'approver' role may change the tenant's LLM.")

    @router.get("", response_model=TenantLLMStatus)
    def get_tenant_llm(tenant: Dict[str, Any] = Depends(authenticate)):
        """Which LLM this tenant uses. The API key is never returned, only its last characters."""
        settings = store.get(tenant["tenant_id"])
        return TenantLLMStatus(configured=settings is not None, settings=settings, can_store_keys=store.can_store_keys)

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
        return TenantLLMStatus(configured=True, settings=settings, can_store_keys=True)

    @router.delete("", response_model=TenantLLMStatus)
    def delete_tenant_llm(tenant: Dict[str, Any] = Depends(authenticate)):
        """Removes the tenant's LLM and its stored key. The server's LLM, if any, applies again."""
        require_approver(tenant)
        if not store.delete(tenant["tenant_id"]):
            raise HTTPException(status_code=404, detail="This tenant has no LLM of its own.")
        return TenantLLMStatus(configured=False, can_store_keys=store.can_store_keys)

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
