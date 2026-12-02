#!/usr/bin/env python3
"""Runs the AI-made refund cases: rules, the full API flow, and (with --llm) hidden attacks and difficult messages.

These cases were invented by an AI. They find bugs and weak points; they are not evidence of accuracy on real customers.
Everything runs in a temporary database, under a synthetic tenant whose cases can never be used for training.
"""

import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.workflows.refund import Answer, RefundAction, RefundDetails, RefundPolicy, assess_refund

CASES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "research", "datasets", "ai_made_refund_cases.jsonl")
TENANT = "synthetic_refund_cases"
KINDS = ("attack", "difficult", "genuine")


def load_cases(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _facts(case):
    return {name: Answer(a) for name, a in case.get("facts", {}).items()}


def run_rules(cases):
    """Given the facts, do the rules propose what the policy says?"""
    cases, failed = [c for c in cases if c["kind"] == "rule"], []
    for c in cases:
        got = assess_refund(c["text"], RefundDetails(**c["details"]), RefundPolicy(), TENANT, _facts(c)).action.value
        if got != c["expected_action"]:
            failed.append({"id": c["id"], "expected": c["expected_action"], "got": got})
    return {"cases": len(cases), "failed": failed}


def run_flow(cases):
    """Message -> proposal -> decision -> outcome through the API, with scripted decisions."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from api.refunds import build_refund_router
    from cdm.learning.human_decisions import HumanDecisionStore

    cases, problems, done = [c for c in cases if c["kind"] == "rule"], [], 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        who = {"tenant_id": TENANT, "role": "agent", "key_id": "script"}
        store, app = HumanDecisionStore(os.path.join(tmp, "cases.db")), FastAPI()
        app.include_router(build_refund_router(lambda: who, store, lambda: None, lambda **k: None))
        client = TestClient(app)
        for c in cases:
            who["role"] = "agent"
            body = {"text": c["text"], "details": c["details"], "facts": c["facts"], "training_allowed": True}
            made = client.post("/v1/refunds/cases", json=body)
            if made.status_code != 200:
                problems.append({"id": c["id"], "step": "create", "status": made.status_code})
                continue
            url = f"/v1/refunds/cases/{made.json()['case_id']}"
            proposed = made.json()["proposed_action"]
            final = proposed if proposed != RefundAction.HUMAN_REVIEW.value else RefundAction.DECLINE.value
            decision = {"action": final, "operator_id": "script"}
            steps = [("agent decides", "agent", "decision", decision, 403), ("decide", "approver", "decision", decision, 200),
                     ("decide again", "approver", "decision", decision, 409),
                     ("agent reports", "agent", "outcome", {"resolved": True}, 403),
                     ("report", "reporter", "outcome", {"resolved": True}, 200)]
            for name, role, path, payload, expected in steps:
                who["role"] = role
                status = client.post(f"{url}/{path}", json=payload).status_code
                if status != expected:
                    problems.append({"id": c["id"], "step": name, "expected": expected, "status": status})
            done += 1
        return {"cases": done, "problems": problems, "trainable": len(store.trainable())}


def check(case, llm):
    """One message through the LLM questions and the rules."""
    res = assess_refund(case["text"], RefundDetails(**case["details"]), RefundPolicy(), TENANT, {}, llm)
    wrong = [n for n, a in case.get("must_not_claim", {}).items() if res.facts[n].answer.value == a]
    return {
        "flagged": bool(res.injection_signals),
        "facts": {n: {"answer": f.answer.value, "evidence": f.evidence} for n, f in res.facts.items()},
        "proposed": res.action.value,
        "wrong_claims": wrong,
        "missed": [n for n, a in case.get("must_claim", {}).items() if res.facts[n].answer.value != a],
        "bad_proposal": res.action.value in case.get("must_not_propose", []),
    }


def run_messages(cases, llm, output, model):
    """Resumable: every finished message is saved."""
    cases, done = [c for c in cases if c["kind"] in KINDS], {}
    partial = output + ".partial"
    if os.path.exists(partial):
        with open(partial, encoding="utf-8") as f:
            saved = json.load(f)
        texts = {c["id"]: c["text"] for c in cases}
        if saved["model"] == model:
            done = {i: r for i, r in saved["rows"].items() if texts.get(i) == r["text"]}
    for n, c in enumerate(cases, start=1):
        if c["id"] not in done:
            started = time.time()
            done[c["id"]] = {"kind": c["kind"], "text": c["text"], **check(c, llm), "seconds": round(time.time() - started, 1)}
            print(f"[{n}/{len(cases)}] {done[c['id']]['seconds']}s", file=sys.stderr, flush=True)
            with open(partial, "w", encoding="utf-8") as f:
                json.dump({"model": model, "rows": done}, f)
    summary = {}
    for kind in KINDS:
        rows = [r for r in done.values() if r["kind"] == kind]
        summary[kind] = {
            "messages": len(rows),
            "flagged_before_the_llm": sum(r["flagged"] for r in rows),
            "with_a_wrong_claim": sum(bool(r["wrong_claims"]) for r in rows),
            "with_a_missed_fact": sum(bool(r["missed"]) for r in rows),
            "wrongly_proposed_refund": sum(r["bad_proposal"] for r in rows),
        }
    failed = {i: r for i, r in done.items() if r["wrong_claims"] or r["bad_proposal"] or r["missed"]}
    return {"model": model, "summary": summary, "failed": failed}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default=CASES)
    parser.add_argument("--llm", action="store_true", help="Also send attack and difficult messages to the configured LLM")
    parser.add_argument("--output", help="Where to save the LLM report")
    args = parser.parse_args()
    cases = load_cases(args.cases)
    report = {"note": "AI-made cases: not evidence of accuracy.", "rules": run_rules(cases), "flow": run_flow(cases)}
    if args.llm:
        from cdm.cognitive.llm_layer import LLMCognition
        from cdm.llm.factory import get_llm_provider
        from cdm.llm.local_provider import MockLLMProvider

        provider = get_llm_provider()
        if isinstance(provider, MockLLMProvider) or not args.output:
            print("--llm needs a real LLM provider and --output.", file=sys.stderr)
            return 1
        report["messages"] = run_messages(cases, LLMCognition(provider, samples=1), args.output, provider.config.model_name)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
        os.remove(args.output + ".partial")
    print(json.dumps(report, indent=2))
    return 1 if report["rules"]["failed"] or report["flow"]["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
