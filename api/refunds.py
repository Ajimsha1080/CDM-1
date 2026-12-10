"""Refund review endpoints: propose, let a person decide, record what happened."""

import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator

from cdm.learning.case_memory import apply_precedents, find_precedents
from cdm.learning.human_decisions import AlreadyDecided, HumanCase, HumanDecisionStore
from cdm.workflows.refund import Answer, FACT_QUESTIONS, RefundAction, RefundDetails, RefundPolicy, assess_refund


class RefundCaseRequest(BaseModel):
    # The policy belongs to the tenant, so a request that tries to bring its own is refused, not ignored
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=8192, description="Customer message, without personal details")
    details: RefundDetails = Field(default_factory=RefundDetails)
    facts: Dict[str, Answer] = Field(default_factory=dict, description=f"Known answers for: {sorted(FACT_QUESTIONS)}")
    training_allowed: bool = Field(default=False, description="Whether this case may later be used for training")

    @field_validator("facts")
    @classmethod
    def known_facts(cls, v: Dict[str, Answer]) -> Dict[str, Answer]:
        unknown = set(v) - set(FACT_QUESTIONS)
        if unknown:
            raise ValueError(f"Unknown facts: {sorted(unknown)}")
        return v


class RefundDecisionRequest(BaseModel):
    action: RefundAction
    operator_id: str = Field(..., min_length=1, max_length=128)
    note: Optional[str] = Field(default=None, max_length=2048)
    facts: Optional[Dict[str, Answer]] = Field(
        default=None, description=f"The reviewer's own answers for: {sorted(FACT_QUESTIONS)}. All three, or none."
    )

    @field_validator("facts")
    @classmethod
    def all_known_facts(cls, v: Optional[Dict[str, Answer]]) -> Optional[Dict[str, Answer]]:
        if v is not None and set(v) != set(FACT_QUESTIONS):
            raise ValueError(f"Give an answer for each of: {sorted(FACT_QUESTIONS)}")
        return v


class RefundOutcomeRequest(BaseModel):
    refund_paid: Optional[bool] = None
    resolved: Optional[bool] = None
    reopened: Optional[bool] = None
    hours_to_resolve: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


REFUND_WORKFLOW = "refund"


def build_refund_router(
    authenticate: Callable[..., Dict[str, Any]],
    store: HumanDecisionStore,
    get_llm: Callable[[], Optional[Any]],
    record_usage: Callable[..., None],
    get_tenant_llm: Optional[Callable[[str], Optional[Any]]] = None,
) -> APIRouter:
    # Legacy: new integrations use the refund_request pack under /v1/workflows, like every other domain
    router = APIRouter(prefix="/v1/refunds", tags=["Refunds (legacy)"], deprecated=True)

    def require_approver(tenant: Dict[str, Any]) -> None:
        if tenant.get("role", "agent") != "approver":
            raise HTTPException(status_code=403, detail="Only keys with 'approver' role may decide cases.")

    def current_policy(tenant_id: str) -> RefundPolicy:
        saved = store.get_policy(tenant_id, "refund")
        return RefundPolicy(**saved) if saved else RefundPolicy()

    def llm_for(tenant_id: str) -> Optional[Any]:
        """The tenant's own LLM if it saved one; otherwise the server's."""
        return get_tenant_llm(tenant_id) if get_tenant_llm is not None else get_llm()

    def found(case: Optional[HumanCase]) -> HumanCase:
        # Only refund cases: other workflows' cases are decided under /v1/workflows, against their own actions
        if case is None or case.workflow != REFUND_WORKFLOW:
            raise HTTPException(status_code=404, detail="Case not found.")
        return case

    @router.post("/cases", response_model=HumanCase)
    def create_case(req: RefundCaseRequest, tenant: Dict[str, Any] = Depends(authenticate)):
        """Assesses a refund request and queues it for a person. Never issues a refund."""
        started = time.perf_counter()
        policy = current_policy(tenant["tenant_id"])
        assessment = assess_refund(
            text=req.text, details=req.details, policy=policy, tenant_id=tenant["tenant_id"],
            caller_facts=req.facts, llm=llm_for(tenant["tenant_id"]),
        )
        assessment = apply_precedents(assessment, find_precedents(store, tenant["tenant_id"], "refund", req.text))
        case = store.create(
            tenant_id=tenant["tenant_id"],
            workflow=REFUND_WORKFLOW,
            text=req.text,
            details={**req.details.model_dump(), "policy": policy.model_dump()},
            assessment=assessment.model_dump(mode="json"),
            proposed_action=assessment.action.value,
            training_allowed=req.training_allowed,
        )
        record_usage(
            tenant_id=tenant["tenant_id"], endpoint="/v1/refunds/cases", task="refund",
            latency_ms=(time.perf_counter() - started) * 1000.0, status_code=200,
        )
        return case

    @router.get("/cases", response_model=List[HumanCase])
    def list_cases(
        status: Optional[str] = Query(default=None, pattern="^(pending|decided)$"),
        limit: int = Query(default=50, ge=1, le=200),
        tenant: Dict[str, Any] = Depends(authenticate),
    ):
        return store.list(tenant["tenant_id"], status=status, limit=limit, workflow=REFUND_WORKFLOW)

    @router.get("/stats")
    def case_stats(tenant: Dict[str, Any] = Depends(authenticate)):
        """How often people agree with the proposals."""
        return store.stats(tenant["tenant_id"], REFUND_WORKFLOW)

    @router.get("/policy", response_model=RefundPolicy)
    def get_policy(tenant: Dict[str, Any] = Depends(authenticate)):
        return current_policy(tenant["tenant_id"])

    @router.put("/policy", response_model=RefundPolicy)
    def set_policy(req: RefundPolicy, tenant: Dict[str, Any] = Depends(authenticate)):
        """Replaces the tenant's refund policy. Earlier versions are kept."""
        require_approver(tenant)
        store.set_policy(tenant["tenant_id"], "refund", req.model_dump(), f"key:{tenant.get('key_id', 'unknown')}")
        return current_policy(tenant["tenant_id"])

    @router.get("/cases/{case_id}", response_model=HumanCase)
    def get_case(case_id: str, tenant: Dict[str, Any] = Depends(authenticate)):
        return found(store.get(tenant["tenant_id"], case_id))

    @router.post("/cases/{case_id}/decision", response_model=HumanCase)
    def decide_case(case_id: str, req: RefundDecisionRequest, tenant: Dict[str, Any] = Depends(authenticate)):
        """A person's final decision. The reviewer is tied to the API key that authenticated."""
        require_approver(tenant)
        if req.action == RefundAction.HUMAN_REVIEW:
            raise HTTPException(status_code=422, detail="Choose a final action.")
        reviewer = f"{req.operator_id}@key:{tenant.get('key_id', 'unknown')}"
        found(store.get(tenant["tenant_id"], case_id))
        try:
            reviewed = {name: answer.value for name, answer in req.facts.items()} if req.facts else None
            return store.decide(tenant["tenant_id"], case_id, req.action.value, reviewer, req.note, reviewed)
        except KeyError:
            raise HTTPException(status_code=404, detail="Case not found.")
        except AlreadyDecided as e:
            raise HTTPException(status_code=409, detail=str(e))

    @router.post("/cases/{case_id}/outcome", response_model=HumanCase)
    def record_outcome(case_id: str, req: RefundOutcomeRequest, tenant: Dict[str, Any] = Depends(authenticate)):
        """What really happened afterwards. Needs an approver key, or a reporter key for the business's own systems."""
        if tenant.get("role", "agent") not in ("approver", "reporter"):
            raise HTTPException(status_code=403, detail="Only keys with 'approver' or 'reporter' role may record outcomes.")
        outcome = req.model_dump(exclude_none=True)
        if not outcome:
            raise HTTPException(status_code=422, detail="At least one outcome field is required.")
        found(store.get(tenant["tenant_id"], case_id))
        try:
            return store.record_outcome(
                tenant["tenant_id"], case_id, outcome, reporter=f"key:{tenant.get('key_id', 'unknown')}"
            )
        except KeyError:
            raise HTTPException(status_code=404, detail="Case not found.")
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))

    return router
