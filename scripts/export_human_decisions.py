#!/usr/bin/env python3
"""Exports decided cases that tenants allowed for training, as a labelled dataset, for any workflow."""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.data.curated_corpus import save_dataset_to_disk
from cdm.data.data_contracts import CandidateAction, DecisionExample, LabelProvenance, OutcomeLabel, TargetDecision
from cdm.learning.human_decisions import HumanDecisionStore

REFUND_ACTIONS = [
    CandidateAction(action_id="act_issue_refund", name="issue_refund", description="Refund the customer."),
    CandidateAction(action_id="act_decline_refund", name="decline_refund", description="Decline the refund request."),
    CandidateAction(action_id="act_request_info", name="request_info", description="Ask the customer for missing information."),
]


def _outcome(case) -> "OutcomeLabel | None":
    """What really happened, when it was recorded: success, else resolved without reopening."""
    o = case.outcome or {}
    good = o.get("success", o.get("resolved"))
    if good is not None and o.get("reopened"):
        good = False
    hours = o.get("hours_to_resolve")
    if good is None and hours is None:
        return None
    return OutcomeLabel(
        observed_outcome_binary=None if good is None else int(bool(good)),
        observed_resolution_time_hours=None if hours is None else float(hours),
    )


def pack_example(case) -> DecisionExample:
    """A case from a tenant's own workflow pack: its actions are the candidates, its records the features."""
    actions = case.details.get("actions") or [case.human_action]
    records = case.details.get("records") or {}
    features = {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in records.items() if v is not None}
    return DecisionExample(
        example_id=f"HUMAN-{case.case_id}",
        domain=case.workflow,
        input_text=case.text,
        structured_features=features,
        candidate_actions=[CandidateAction(action_id=a, name=a, description=a.replace("_", " ")) for a in actions],
        target_decision=TargetDecision(selected_candidate_id=case.human_action),
        label_provenance=LabelProvenance(
            source_type="human_decision", verifier_id=case.reviewer, verification_method="operational_review",
            synthetic=False, notes=f"workflow={case.workflow} pack_version={case.details.get('pack_version')}",
        ),
        outcome_label=_outcome(case),
    )


def to_example(case) -> DecisionExample:
    if case.workflow != "refund":
        return pack_example(case)
    features = {"domain": "customer_support"}
    if case.details.get("amount") is not None:
        features["monetary_value_usd"] = float(case.details["amount"])
    return DecisionExample(
        example_id=f"HUMAN-{case.case_id}",
        domain="customer_support",
        input_text=case.text,
        structured_features=features,
        candidate_actions=REFUND_ACTIONS,
        target_decision=TargetDecision(
            binary_decision=1 if case.human_action == "act_issue_refund" else 0, selected_candidate_id=case.human_action
        ),
        label_provenance=LabelProvenance(
            source_type="human_decision", verifier_id=case.reviewer, verification_method="operational_review", synthetic=False
        ),
        outcome_label=_outcome(case),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_db = os.environ.get("CDM_MEMORY_DB", os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), "cognitive_memory.db"))
    parser.add_argument("--db", default=default_db)
    parser.add_argument("--tenant", default=None, help="Only this tenant")
    parser.add_argument("--workflow", default=None, help="Only this workflow, e.g. refund or a pack name")
    parser.add_argument("--output", default="research/datasets/human_decisions.jsonl")
    args = parser.parse_args()
    if not os.path.isfile(args.db):
        print(f"No database at {args.db}.", file=sys.stderr)
        return 1
    cases = HumanDecisionStore(args.db).trainable(args.tenant)
    examples = [to_example(c) for c in cases if args.workflow in (None, c.workflow)]
    if not examples:
        print("No decided cases that allow training.", file=sys.stderr)
        return 1
    save_dataset_to_disk(examples, args.output)
    print(f"Wrote {len(examples)} cases to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
