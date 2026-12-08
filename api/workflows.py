"""Workflows for any domain: a tenant defines a pack, sends cases, a person decides, outcomes teach the system.

The built-in refund workflow keeps its own endpoints (/v1/refunds); its LLM check, statistics and autonomy level are
also available here under the name 'refund'.
"""

import os
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field

from cdm.learning.autonomy import autonomy
from cdm.learning.case_memory import find_precedents, semantic_precedents_enabled
from cdm.learning.human_decisions import AlreadyDecided, HumanCase, HumanDecisionStore
from cdm.learning.outcomes import expected_outcomes
from cdm.workflows.llm_check import MAX_EXAMPLES, check_llm
from cdm.workflows.pack_store import PackStore
from cdm.workflows.packs import (
    NAME_PATTERN, RESERVED_PACK_NAMES, WorkflowPack, apply_precedents, assess_case, extract_facts, load_pack,
)
from cdm.workflows.refund import FACT_QUESTIONS, Answer, extract_facts_with_llm

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cdm", "workflows", "examples")
REFUND = "refund"


class CaseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=8192, description="The message, without personal details")
    records: Dict[str, Any] = Field(default_factory=dict, description="Values from the business's own systems")
    facts: Dict[str, Answer] = Field(default_factory=dict, description="Answers the calling system already knows")
    training_allowed: bool = False


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(..., max_length=48)
    operator_id: str = Field(..., min_length=1, max_length=128)
    note: Optional[str] = Field(default=None, max_length=2048)
    facts: Optional[Dict[str, Answer]] = Field(default=None, description="The reviewer's answers: all questions, or none")


class OutcomeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resolved: Optional[bool] = None
    reopened: Optional[bool] = None
    success: Optional[bool] = None
    hours_to_resolve: Optional[float] = Field(default=None, ge=0, allow_inf_nan=False)


class LabelledMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=8192)
    facts: Dict[str, Answer]


class LLMCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    examples: List[LabelledMessage] = Field(default_factory=list, max_length=MAX_EXAMPLES)
    use_reviewed_cases: bool = Field(default=False, description="Also use cases whose reviewer confirmed the answers")


def build_workflow_router(
    authenticate: Callable[..., Dict[str, Any]],
    store: HumanDecisionStore,
    packs: PackStore,
    get_llm: Callable[[str], Optional[Any]],
    record_usage: Callable[..., None] = lambda **k: None,
    get_embedder: Callable[[], Optional[Callable[[str], List[float]]]] = lambda: None,
) -> APIRouter:
    router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
    WorkflowName = Path(..., pattern=NAME_PATTERN)

    def require(tenant: Dict[str, Any], *roles: str) -> None:
        if tenant.get("role", "agent") not in roles:
            raise HTTPException(status_code=403, detail=f"Only keys with role {' or '.join(roles)} may do this.")

    def pack_or_404(tenant_id: str, name: str, version: Optional[int] = None):
        found = packs.get(tenant_id, name, version)
        if found is None:
            raise HTTPException(status_code=404, detail=f"No workflow '{name}'.")
        return found

    def policy_for(tenant_id: str, pack: WorkflowPack) -> Dict[str, Any]:
        saved = store.get_policy(tenant_id, pack.name) or {}
        return pack.check_policy({k: v for k, v in saved.items() if k in pack.policy})

    def case_or_404(tenant_id: str, name: str, case_id: str) -> HumanCase:
        case = store.get(tenant_id, case_id)
        if case is None or case.workflow != name:
            raise HTTPException(status_code=404, detail="Case not found.")
        return case

    def questions_for(tenant_id: str, name: str) -> Dict[str, str]:
        return dict(FACT_QUESTIONS) if name == REFUND else pack_or_404(tenant_id, name)[1].questions

    # --- Packs -------------------------------------------------------------------------------------------------

    @router.get("")
    def list_workflows(tenant: Dict[str, Any] = Depends(authenticate)):
        return {
            "built_in": [{"name": REFUND, "title": "Refund requests", "endpoint": "/v1/refunds"}],
            "packs": packs.list(tenant["tenant_id"]),
        }

    @router.get("/examples")
    def list_examples(tenant: Dict[str, Any] = Depends(authenticate)):
        """Ready-made packs to start from: copy one, change it, and PUT it under your own name."""
        names = sorted(f[:-5] for f in os.listdir(EXAMPLES_DIR) if f.endswith(".json"))
        return [load_pack(os.path.join(EXAMPLES_DIR, f"{n}.json")).model_dump(by_alias=True, exclude_none=True) for n in names]

    @router.put("/{name}")
    def save_workflow(pack: WorkflowPack, name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Defines or changes a workflow. Each save is a new version; cases keep the version they were assessed with."""
        require(tenant, "approver")
        if pack.name != name:
            raise HTTPException(status_code=422, detail="The pack's name must match the address.")
        if name in RESERVED_PACK_NAMES or name == "examples":
            raise HTTPException(status_code=422, detail=f"'{name}' is the built-in refund workflow; choose another name.")
        version = packs.save(tenant["tenant_id"], pack, f"key:{tenant.get('key_id', 'unknown')}")
        return {"name": name, "version": version}

    @router.get("/{name}")
    def get_workflow(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        version, pack = pack_or_404(tenant["tenant_id"], name)
        return {
            "version": version,
            "pack": pack.model_dump(by_alias=True, exclude_none=True),
            "policy": policy_for(tenant["tenant_id"], pack),
        }

    @router.delete("/{name}")
    def retire_workflow(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Stops new cases. Existing cases can still be decided, and every version is kept."""
        require(tenant, "approver")
        if not packs.retire(tenant["tenant_id"], name, f"key:{tenant.get('key_id', 'unknown')}"):
            raise HTTPException(status_code=404, detail=f"No workflow '{name}'.")
        return {"name": name, "retired": True}

    @router.get("/{name}/policy")
    def get_policy(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        return policy_for(tenant["tenant_id"], pack_or_404(tenant["tenant_id"], name)[1])

    @router.put("/{name}/policy")
    def set_policy(values: Dict[str, Any], name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Sets the business's policy values for this workflow. Earlier values are kept."""
        require(tenant, "approver")
        pack = pack_or_404(tenant["tenant_id"], name)[1]
        try:
            checked = pack.check_policy(values)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        store.set_policy(tenant["tenant_id"], name, checked, f"key:{tenant.get('key_id', 'unknown')}")
        return checked

    # --- Cases -------------------------------------------------------------------------------------------------

    @router.post("/{name}/cases", response_model=HumanCase)
    def create_case(req: CaseRequest, name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Assesses a case and queues it for a person. Never acts by itself."""
        started = time.perf_counter()
        tenant_id = tenant["tenant_id"]
        version, pack = pack_or_404(tenant_id, name)
        policy = policy_for(tenant_id, pack)
        try:
            records = pack.check_records(req.records)
            assessment = assess_case(pack, req.text, records, policy, tenant_id, req.facts, get_llm(tenant_id))
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        embed = get_embedder() if semantic_precedents_enabled() else None
        precedents = find_precedents(store, tenant_id, name, req.text, embed=embed)
        assessment = apply_precedents(assessment, precedents, pack.final_actions)
        level = autonomy(store.stats(tenant_id, name), packs.latest_llm_check(tenant_id, name), get_llm(tenant_id) is not None)
        assessment = assessment.model_copy(update={
            "expected_outcomes": expected_outcomes(store, tenant_id, name),
            "autonomy_level": level["level"],
            "pack_version": version,
        })
        case = store.create(
            tenant_id=tenant_id, workflow=name, text=req.text,
            details={"records": records, "policy": policy, "pack_version": version, "actions": pack.final_actions},
            assessment=assessment.model_dump(mode="json"), proposed_action=assessment.action,
            training_allowed=req.training_allowed,
        )
        record_usage(
            tenant_id=tenant_id, endpoint=f"/v1/workflows/{name}/cases", task=f"workflow:{name}",
            latency_ms=(time.perf_counter() - started) * 1000.0, status_code=200,
        )
        return case

    @router.get("/{name}/cases", response_model=List[HumanCase])
    def list_cases(
        name: str = WorkflowName,
        status: Optional[str] = Query(default=None, pattern="^(pending|decided)$"),
        limit: int = Query(default=50, ge=1, le=200),
        tenant: Dict[str, Any] = Depends(authenticate),
    ):
        return store.list(tenant["tenant_id"], status=status, limit=limit, workflow=name)

    @router.get("/{name}/cases/{case_id}", response_model=HumanCase)
    def get_case(name: str = WorkflowName, case_id: str = Path(..., max_length=64), tenant: Dict[str, Any] = Depends(authenticate)):
        return case_or_404(tenant["tenant_id"], name, case_id)

    @router.post("/{name}/cases/{case_id}/decision", response_model=HumanCase)
    def decide_case(
        req: DecisionRequest, name: str = WorkflowName, case_id: str = Path(..., max_length=64),
        tenant: Dict[str, Any] = Depends(authenticate),
    ):
        """A person's final decision, checked against the pack version the case was assessed with."""
        require(tenant, "approver")
        tenant_id = tenant["tenant_id"]
        case = case_or_404(tenant_id, name, case_id)
        _, pack = pack_or_404(tenant_id, name, case.details.get("pack_version"))
        if req.action not in pack.final_actions:
            raise HTTPException(status_code=422, detail=f"Choose one of {pack.final_actions}.")
        if req.facts is not None and set(req.facts) != set(pack.questions):
            raise HTTPException(status_code=422, detail=f"Give an answer for each of: {sorted(pack.questions)}")
        reviewer = f"{req.operator_id}@key:{tenant.get('key_id', 'unknown')}"
        reviewed = {k: v.value for k, v in req.facts.items()} if req.facts else None
        try:
            return store.decide(tenant_id, case_id, req.action, reviewer, req.note, reviewed)
        except AlreadyDecided as e:
            raise HTTPException(status_code=409, detail=str(e))

    @router.post("/{name}/cases/{case_id}/outcome", response_model=HumanCase)
    def record_outcome(
        req: OutcomeRequest, name: str = WorkflowName, case_id: str = Path(..., max_length=64),
        tenant: Dict[str, Any] = Depends(authenticate),
    ):
        """What really happened afterwards. These outcomes become the 'expected outcomes' shown on later cases."""
        require(tenant, "approver", "reporter")
        case_or_404(tenant["tenant_id"], name, case_id)
        outcome = req.model_dump(exclude_none=True)
        if not outcome:
            raise HTTPException(status_code=422, detail="At least one outcome field is required.")
        try:
            return store.record_outcome(tenant["tenant_id"], case_id, outcome, reporter=f"key:{tenant.get('key_id', 'unknown')}")
        except ValueError as e:
            raise HTTPException(status_code=409, detail=str(e))

    # --- Measuring: works for packs and for the built-in refund workflow --------------------------------------

    @router.get("/{name}/stats")
    def stats(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        questions_for(tenant["tenant_id"], name)
        return {
            **store.stats(tenant["tenant_id"], name),
            "expected_outcomes": expected_outcomes(store, tenant["tenant_id"], name),
        }

    @router.post("/{name}/llm-check")
    def llm_check(req: LLMCheckRequest, name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Measures this tenant's LLM on labelled messages, plus fixed probe messages. The result is kept."""
        require(tenant, "approver")
        tenant_id = tenant["tenant_id"]
        questions = questions_for(tenant_id, name)
        llm = get_llm(tenant_id)
        if llm is None:
            raise HTTPException(status_code=409, detail="No LLM is in use for this tenant, so there is nothing to check.")
        examples = [e.model_dump(mode="json") for e in req.examples]
        if req.use_reviewed_cases:
            for case in store.list(tenant_id, status="decided", limit=MAX_EXAMPLES, workflow=name):
                if case.reviewed_facts and not case.assessment.get("injection_signals"):
                    examples.append({"text": case.text, "facts": case.reviewed_facts})
        if not examples:
            raise HTTPException(status_code=422, detail="Give labelled examples, or use_reviewed_cases with reviewed cases.")
        if name == REFUND:
            extract = lambda text: extract_facts_with_llm(llm, text, tenant_id)  # noqa: E731 - the extractor refunds really use
        else:
            extract = lambda text: extract_facts(llm, text, questions, tenant_id)  # noqa: E731
        started = time.perf_counter()
        result = check_llm(extract, list(questions), examples)
        result["seconds"] = round(time.perf_counter() - started, 1)
        packs.save_llm_check(tenant_id, name, result)
        return result

    @router.get("/{name}/autonomy")
    def get_autonomy(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """How much this workflow has earned: shadow, suggest or auto-eligible, and what the next level needs."""
        tenant_id = tenant["tenant_id"]
        questions_for(tenant_id, name)
        return autonomy(store.stats(tenant_id, name), packs.latest_llm_check(tenant_id, name), get_llm(tenant_id) is not None)

    return router
