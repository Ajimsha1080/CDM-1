"""Workflows for any domain: a tenant defines a pack, sends cases, a person decides, outcomes teach the system.

The built-in refund workflow keeps its own endpoints (/v1/refunds); its LLM check, statistics and autonomy level are
also available here under the name 'refund'.
"""

import hashlib
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field

from cdm.learning.autonomy import autonomy
from cdm.learning.case_memory import find_precedents, forget_case, semantic_precedents_enabled
from cdm.learning.general_scorer import (
    HASHED_ENCODER, TEXT_ENCODER, AutoRetrainer, NotEnoughData, ScorerStore, hashed_words, shadow_stats, train,
)
from cdm.learning.human_decisions import AlreadyDecided, HumanCase, HumanDecisionStore
from cdm.learning.outcomes import expected_outcomes
from cdm.learning.pilot_report import build_report, live_cases
from cdm.workflows.llm_check import MAX_EXAMPLES, check_llm
from cdm.workflows.pack_store import PackStore
from cdm.workflows.packs import (
    NAME_PATTERN, RESERVED_PACK_NAMES, WorkflowPack, apply_precedents, assess_case, extract_facts, load_pack,
)
from cdm.workflows.refund import FACT_QUESTIONS, Answer, extract_facts_with_llm
from cdm.workflows.rule_check import check_rules
from cdm.workflows.unfamiliar import review_unfamiliar
from cdm.world_model.workflow_model import WorldModelCache, plan_check, plan_for_goal

EXAMPLES_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "cdm", "workflows", "examples")
REFUND = "refund"
log = logging.getLogger(__name__)


def llm_identity(llm: Any) -> Optional[str]:
    """Which LLM this is: provider, model and address. A check measured one LLM; it says nothing about another."""
    if llm is None:
        return None
    provider = getattr(llm, "provider", llm)
    config = getattr(provider, "config", None)
    address = getattr(provider, "api_base", None) or getattr(config, "api_base", None) or ""
    return f"{type(provider).__name__}|{getattr(config, 'model_name', '')}|{address}"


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


MAX_IMPORT = 200
REPORT_MAX_CASES = 50000
MAX_IMPORT_WITH_LLM = 20


class ImportedCase(BaseModel):
    """A case your team already decided, from before CDM."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=8192, description="The message, without personal details")
    records: Dict[str, Any] = Field(default_factory=dict)
    action: str = Field(..., max_length=48, description="What your team decided: one of the workflow's actions")
    operator_id: str = Field(..., min_length=1, max_length=128, description="Who decided")
    decided_at: Optional[float] = Field(default=None, gt=0, allow_inf_nan=False, description="When, in Unix seconds")
    note: Optional[str] = Field(default=None, max_length=2048)
    facts: Optional[Dict[str, Answer]] = Field(default=None, description="The reviewer's answers: all questions, or none")
    outcome: Optional[OutcomeRequest] = None
    external_id: Optional[str] = Field(
        default=None, min_length=1, max_length=128,
        description="Your own reference for the case (not a person's name or details); importing it again skips it",
    )
    training_allowed: bool = False


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: List[ImportedCase] = Field(..., min_length=1, max_length=MAX_IMPORT)
    use_llm: bool = Field(
        default=False,
        description=f"Read each message with this tenant's LLM, as live cases are (at most {MAX_IMPORT_WITH_LLM} cases per request)",
    )


class LabelledMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(..., min_length=1, max_length=8192)
    facts: Dict[str, Answer]


class RuleCheckRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pack: Optional[WorkflowPack] = Field(
        default=None, description="Rules to check before saving them; leave out to check the saved ones",
    )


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
    get_embedder_name: Callable[[], Optional[str]] = lambda: TEXT_ENCODER,
    scorers: Optional[ScorerStore] = None,
) -> APIRouter:
    router = APIRouter(prefix="/v1/workflows", tags=["Workflows"])
    WorkflowName = Path(..., pattern=NAME_PATTERN)
    world_models = WorldModelCache()
    retrainer = AutoRetrainer(scorers) if scorers is not None else None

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
        try:
            return pack.check_policy({k: v for k, v in saved.items() if k in pack.policy})
        except ValueError as e:
            # Never fall back to defaults silently: that could quietly change a business limit
            raise HTTPException(status_code=409, detail=(
                f"The saved policy does not fit this workflow version: {e} "
                f"Set the policy again (PUT /v1/workflows/{pack.name}/policy)."
            ))

    def case_or_404(tenant_id: str, name: str, case_id: str) -> HumanCase:
        case = store.get(tenant_id, case_id)
        if case is None or case.workflow != name:
            raise HTTPException(status_code=404, detail="Case not found.")
        return case

    def world_model(tenant_id: str, name: str, version: int, pack: WorkflowPack):
        """This workflow's world model; it reads the messages too when a text encoder is on."""
        embed = get_embedder()
        return world_models.get(store, tenant_id, name, version, pack, embed, get_embedder_name() if embed else None)

    def encoders() -> Dict[str, Callable[[str], List[float]]]:
        found: Dict[str, Callable[[str], List[float]]] = {HASHED_ENCODER: hashed_words}
        embed = get_embedder()
        if embed is not None:
            found[get_embedder_name() or TEXT_ENCODER] = lambda text: list(embed(text))
        return found

    def shadow_score(tenant_id: str, name: str, text: str, assessment, records, actions) -> Optional[Dict[str, Any]]:
        """The general network's view of a case, when one is trained. Never changes the proposed action."""
        if scorers is None:
            return None
        found = encoders()
        try:
            scorer, problem = scorers.load(tenant_id, name, found)
            if scorer is None:
                if problem and retrainer is not None:  # trained with an encoder no longer loaded: retrain with this one
                    retrainer.maybe_start(tenant_id, name, lambda: store.trainable(tenant_id, workflow=name), found)
                return {"unavailable": problem} if problem else None
            scores = scorer.score(text, assessment.model_dump(mode="json"), records, actions)
        except Exception:
            # The network only advises: whatever goes wrong with it (turned off or erased meanwhile, a broken
            # stored network), the case is still assessed and queued for a person
            log.exception("Shadow network could not score a case of %s", name)
            return {"unavailable": "The network could not score this case."}
        top = max(scores, key=scores.get)
        return {
            "model_version": getattr(scorer, "version", None), "scores": scores, "top_action": top,
            "agrees_with_rules": top == assessment.action, "used_for_decision": False,
        }

    def questions_for(tenant_id: str, name: str) -> Dict[str, str]:
        return dict(FACT_QUESTIONS) if name == REFUND else pack_or_404(tenant_id, name)[1].questions

    def measured_on(tenant_id: str, name: str, llm: Any) -> Dict[str, Optional[str]]:
        """What an LLM check measured: this LLM (provider, model, address) on these questions, worded this way."""
        questions = json.dumps(questions_for(tenant_id, name), sort_keys=True)
        return {"llm": llm_identity(llm), "questions": hashlib.sha256(questions.encode("utf-8")).hexdigest()}

    def current_llm_check(tenant_id: str, name: str) -> Optional[Dict[str, Any]]:
        """The latest LLM check, only while it still describes the LLM in use and the workflow's questions: after
        either changes, autonomy that needs the check waits for a new one."""
        check = packs.latest_llm_check(tenant_id, name)
        llm = get_llm(tenant_id)
        if check is None or llm is None or check.get("measured_on") != measured_on(tenant_id, name, llm):
            return None
        return check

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
        saved = store.get_policy(tenant["tenant_id"], name) or {}
        try:
            pack.check_policy({k: v for k, v in saved.items() if k in pack.policy})
        except ValueError as e:
            raise HTTPException(status_code=422, detail=(
                f"Your saved policy does not fit this version: {e} Change the policy first "
                f"(PUT /v1/workflows/{name}/policy) to values both versions accept, or keep the old limits in this version."
            ))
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
        level = autonomy(store.stats(tenant_id, name), current_llm_check(tenant_id, name), get_llm(tenant_id) is not None)
        assessment = assessment.model_copy(update={
            "expected_outcomes": expected_outcomes(store, tenant_id, name),
            "autonomy_level": level["level"],
            "pack_version": version,
        })
        world = world_model(tenant_id, name, version, pack)
        answers = {k: f.answer.value for k, f in assessment.facts.items()}
        predicted = world.imagine(answers, records, req.text)
        if predicted is not None:
            predicted["rebuilding"] = world_models.rebuilding(tenant_id, name)
        assessment = assessment.model_copy(update={
            "neural_shadow": shadow_score(tenant_id, name, req.text, assessment, records, pack.final_actions),
            "predicted_outcomes": predicted,
            "familiarity": world.familiarity(answers, records, req.text),
        })
        assessment = assessment.model_copy(update={
            "plan": plan_for_goal(pack.goal, assessment.predicted_outcomes, assessment.action),
            "unfamiliar_review": review_unfamiliar(get_llm(tenant_id), pack, req.text, assessment, records, tenant_id),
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

    @router.post("/{name}/cases/import")
    def import_cases(req: ImportRequest, name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Imports cases your team decided before CDM, with their outcomes, so learning can start from your history.

        Each case gets what CDM's rules would have proposed, then your team's decision. Imported cases are marked
        and left out of the agreement figures that autonomy is earned on: only live use earns it. All cases are
        imported, or none; cases whose external_id was imported before (even if erased since) are skipped."""
        require(tenant, "approver")
        started = time.perf_counter()
        tenant_id = tenant["tenant_id"]
        version, pack = pack_or_404(tenant_id, name)
        if req.use_llm and len(req.cases) > MAX_IMPORT_WITH_LLM:
            raise HTTPException(status_code=422, detail=f"With use_llm, send at most {MAX_IMPORT_WITH_LLM} cases per request.")
        llm = get_llm(tenant_id) if req.use_llm else None
        if req.use_llm and llm is None:
            raise HTTPException(status_code=409, detail="No LLM is in use for this tenant; import without use_llm.")
        refs = [c.external_id for c in req.cases if c.external_id]
        if len(refs) != len(set(refs)):
            raise HTTPException(status_code=422, detail="Each external_id may appear only once per request.")
        already = store.existing_external_ids(tenant_id, name, refs)
        policy = policy_for(tenant_id, pack)
        now = time.time()
        problems: List[str] = []
        items: List[Dict[str, Any]] = []
        for i, c in enumerate(req.cases):
            if c.external_id and c.external_id in already:
                continue
            if c.action not in pack.final_actions:
                problems.append(f"case {i}: choose one of {pack.final_actions}")
                continue
            if c.facts is not None and set(c.facts) != set(pack.questions):
                problems.append(f"case {i}: give an answer for each of {sorted(pack.questions)}, or none")
                continue
            if c.decided_at is not None and c.decided_at > now:
                problems.append(f"case {i}: decided_at is in the future")
                continue
            try:
                records = pack.check_records(c.records)
                assessment = assess_case(pack, c.text, records, policy, tenant_id, None, llm)
            except ValueError as e:
                problems.append(f"case {i}: {e}")
                continue
            details = {"records": records, "policy": policy, "pack_version": version, "actions": pack.final_actions}
            if c.external_id:
                details["external_id"] = c.external_id
            outcome = c.outcome.model_dump(exclude_none=True) if c.outcome else None
            items.append({
                "text": c.text, "details": details,
                "assessment": {**assessment.model_copy(update={"pack_version": version}).model_dump(mode="json"), "imported": True},
                "proposed_action": assessment.action, "training_allowed": c.training_allowed,
                "human_action": c.action, "reviewer": f"{c.operator_id}@import:key:{tenant.get('key_id', 'unknown')}",
                "decided_at": c.decided_at if c.decided_at is not None else now + i * 1e-6,
                "note": c.note, "reviewed_facts": {k: v.value for k, v in c.facts.items()} if c.facts else None,
                "outcome": outcome or None,
            })
        if problems:
            raise HTTPException(status_code=422, detail={"imported": 0, "problems": problems[:50]})
        made = store.import_decided(tenant_id, name, items) if items else []
        if made and retrainer is not None:  # a network in use relearns once enough new history arrived
            retrainer.maybe_start(tenant_id, name, lambda: store.trainable(tenant_id, workflow=name), encoders())
        record_usage(
            tenant_id=tenant_id, endpoint=f"/v1/workflows/{name}/cases/import", task=f"workflow:{name}",
            latency_ms=(time.perf_counter() - started) * 1000.0, status_code=200,
        )
        return {
            "imported": len(made),
            "skipped_already_imported": sorted(already),
            "cases": [
                {"case_id": m.case_id, "external_id": m.details.get("external_id"), "proposed_action": m.proposed_action,
                 "human_action": m.human_action}
                for m in made
            ],
        }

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
            decided = store.decide(tenant_id, case_id, req.action, reviewer, req.note, reviewed)
        except AlreadyDecided as e:
            raise HTTPException(status_code=409, detail=str(e))
        if retrainer is not None:  # enough new decisions: the network in use relearns in the background
            retrainer.maybe_start(tenant_id, name, lambda: store.trainable(tenant_id, workflow=name), encoders())
        return decided

    @router.post("/{name}/cases/{case_id}/erase")
    def erase_case(name: str = WorkflowName, case_id: str = Path(..., max_length=64), tenant: Dict[str, Any] = Depends(authenticate)):
        """Erases a case's content, for a request to delete someone's data. The message, records, facts, evidence,
        note and reviewed facts are removed; the decision record (actions, who decided and when, outcome numbers)
        stays for audit. Nothing learns from the case again: the world model drops it at once, and every stored network
        of this workflow loses its weights, a new one being trained without the case."""
        require(tenant, "approver")
        tenant_id = tenant["tenant_id"]
        case = case_or_404(tenant_id, name, case_id)
        if case.erased_at is not None:
            return {"case": case, "already_erased": True}
        erased = store.erase(tenant_id, case_id, f"key:{tenant.get('key_id', 'unknown')}")
        world_models.forget(tenant_id, name, case.text)
        forget_case(tenant_id, case_id)
        networks = None
        if retrainer is not None:
            networks = retrainer.after_erasure(tenant_id, name, lambda: store.trainable(tenant_id, workflow=name), encoders())
        # The erased content and network weights are gone from the tables; rebuild the file so no old copy stays in it
        return {"case": erased, "already_erased": False, "networks": networks, "file_compacted": store.compact()}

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
        result["measured_on"] = measured_on(tenant_id, name, llm)
        packs.save_llm_check(tenant_id, name, result)
        return result

    @router.get("/{name}/autonomy")
    def get_autonomy(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """How much this workflow has earned: shadow, suggest or auto-eligible, and what the next level needs."""
        tenant_id = tenant["tenant_id"]
        questions_for(tenant_id, name)
        return autonomy(store.stats(tenant_id, name), current_llm_check(tenant_id, name), get_llm(tenant_id) is not None)

    # --- The general neural network: trained per workflow, shadow only ------------------------------------------

    def scorers_or_404() -> ScorerStore:
        if scorers is None:
            raise HTTPException(status_code=404, detail="The general network is not enabled on this server.")
        return scorers

    @router.post("/{name}/neural/train")
    def train_network(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Trains this workflow's network on its decided cases whose sender allowed training (training_allowed).

        The most recent cases are held out to measure it, next to the rules on the same cases. From then on it scores
        each new case in shadow mode: shown and measured, never used to decide.
        """
        require(tenant, "approver")
        store_ = scorers_or_404()
        tenant_id = tenant["tenant_id"]
        if name == REFUND:
            raise HTTPException(status_code=422, detail="The built-in refund workflow has no network. Use the refund_request pack, whose network learns from its decided cases.")
        pack_or_404(tenant_id, name)
        cases = store.trainable(tenant_id, workflow=name)
        found = encoders()
        # The loaded text encoder when there is one, else hashed words
        encoder_name = next((n for n in found if n != HASHED_ENCODER), HASHED_ENCODER)
        try:
            scorer, evaluation = train(cases, found[encoder_name], encoder_name)
        except NotEnoughData as e:
            raise HTTPException(status_code=422, detail=str(e))
        version = store_.save(tenant_id, name, scorer, f"key:{tenant.get('key_id', 'unknown')}")
        return {"version": version, "evaluation": evaluation, "mode": "shadow"}

    @router.get("/{name}/world-model")
    def world_model_status(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """What this workflow's world model learned from recorded outcomes, and how it did on held-out cases."""
        tenant_id = tenant["tenant_id"]
        version, pack = pack_or_404(tenant_id, name)
        return {
            **world_model(tenant_id, name, version, pack).report(),
            "rebuilding": world_models.rebuilding(tenant_id, name),
            "goal": pack.goal.model_dump() if pack.goal else None,
            "plan_check": plan_check(pack.goal, store.trainable(tenant_id, workflow=name)),
            "used_for_decision": False,
        }

    @router.post("/{name}/rules/check")
    def rule_check(req: Optional[RuleCheckRequest] = None, name: str = WorkflowName,
                   tenant: Dict[str, Any] = Depends(authenticate)):
        """Replays the rules, saved or proposed, on the cases people already decided here (imported history
        included), next to always proposing the most common decision: a bad rule shows before it meets a live case.
        Changes nothing."""
        tenant_id = tenant["tenant_id"]
        version, saved = pack_or_404(tenant_id, name)
        pack = req.pack if req is not None and req.pack is not None else saved
        if pack.name != name:
            raise HTTPException(status_code=422, detail=f"The pack is named '{pack.name}', not '{name}'.")
        cases = store.list(tenant_id, limit=REPORT_MAX_CASES, workflow=name)
        return {
            "workflow": name,
            "checked": "proposed rules" if pack is not saved else f"saved version {version}",
            **check_rules(pack, cases, policy_for(tenant_id, pack)),
            "truncated": len(cases) >= REPORT_MAX_CASES,
        }

    @router.get("/{name}/report")
    def pilot_report(
        name: str = WorkflowName,
        weeks: Optional[int] = Query(default=None, ge=1, le=520, description="Only cases from the last so many weeks"),
        tenant: Dict[str, Any] = Depends(authenticate),
    ):
        """How CDM did on this workflow's live cases: the rules against your reviewers, the shadow network next to
        the rules on the same cases, the AI's answers against your reviewers', whether the world model's predictions
        came true, unfamiliar cases, waiting time, and week by week. Computed from the stored cases each time."""
        tenant_id = tenant["tenant_id"]
        version, pack = pack_or_404(tenant_id, name)
        cases = store.list(tenant_id, limit=REPORT_MAX_CASES, workflow=name)
        now = time.time()
        report = build_report(cases, weeks=weeks, now=now)
        # The plan check covers the same period as the rest of the report
        live = [c for c in live_cases(cases, weeks, now) if c.status == "decided"]
        in_use = scorers.latest(tenant_id, name) if scorers is not None else None
        level = autonomy(store.stats(tenant_id, name), current_llm_check(tenant_id, name), get_llm(tenant_id) is not None)
        return {
            "workflow": name,
            "version": version,
            **report,
            "cases_read": len(cases),
            "truncated": len(cases) >= REPORT_MAX_CASES,
            "goal": pack.goal.model_dump() if pack.goal else None,
            "plan_check": plan_check(pack.goal, live),
            "network_in_use": None if in_use is None else {
                "version": in_use["version"], "set_by": in_use["set_by"], "at_training": in_use["evaluation"],
            },
            "autonomy": level,
        }

    @router.get("/{name}/neural")
    def network_status(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """The network in use (if any), its measurement at training, and how it did in shadow on decided cases."""
        store_ = scorers_or_404()
        tenant_id = tenant["tenant_id"]
        pack_or_404(tenant_id, name)
        decided = store.list(tenant_id, status="decided", limit=200, workflow=name)
        return {
            "network": store_.latest(tenant_id, name), "mode": "shadow", "shadow": shadow_stats(decided),
            "auto_retrain": retrainer.status(tenant_id, name) if retrainer is not None else None,
        }

    @router.delete("/{name}/neural")
    def turn_off_network(name: str = WorkflowName, tenant: Dict[str, Any] = Depends(authenticate)):
        """Stops shadow scoring for this workflow. Earlier networks are kept."""
        require(tenant, "approver")
        if not scorers_or_404().turn_off(tenant["tenant_id"], name, f"key:{tenant.get('key_id', 'unknown')}"):
            raise HTTPException(status_code=404, detail="This workflow has no network in use.")
        return {"name": name, "network": None}

    router.network_retrainer = retrainer  # for tests and shutdown: waits for retrainings running now
    return router
