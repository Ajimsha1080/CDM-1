"""How often the world model's case models get through on pure noise, and how often they find a real pattern.

Builds many made-up loan_hardship histories and counts, for the `resolved` outcome, which model the world model ends up
using:
- noise: outcomes are coin flips, unrelated to the case. Any case model used here got through by luck.
- either-but-not-both: a plan resolves when exactly one of two facts holds. A straight line cannot separate that, so
  only the neural network can find it.

    python scripts/measure_world_model_noise.py                # 100 histories per setting
    python scripts/measure_world_model_noise.py --runs 20
"""

import argparse
import json
import os
import random
import sys
import tempfile
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api.workflows import EXAMPLES_DIR  # noqa: E402
from cdm.learning.human_decisions import HumanDecisionStore  # noqa: E402
from cdm.workflows.packs import load_pack  # noqa: E402
from cdm.world_model.workflow_model import WorkflowWorldModel  # noqa: E402

LOAN = load_pack(os.path.join(EXAMPLES_DIR, "loan_hardship.json"))
PLAN, DECLINE = "offer_payment_plan", "decline_plan"


def _history(store, kind: str, n: int, seed: int) -> None:
    rng = random.Random(seed)
    for i in range(n):
        more_time, hardship = rng.choice(["yes", "no"]), rng.choice(["yes", "no"])
        if kind == "noise":
            action, resolved = rng.choice([PLAN, DECLINE]), rng.random() < 0.5
        else:
            action, resolved = PLAN, (more_time == "yes") != (hardship == "yes")
        facts = {"wants_more_time": more_time, "hardship_stated": hardship, "disputes_debt": "no"}
        case = store.create(
            tenant_id="t", workflow="loan_hardship", text="About my loan.",
            details={"records": {"balance": rng.uniform(100, 5000), "days_overdue": 20, "plans_last_year": 0}},
            assessment={"facts": {k: {"answer": v} for k, v in facts.items()}, "injection_signals": []},
            proposed_action=action, training_allowed=True,
        )
        store.decide("t", case.case_id, action, "op@key:k", None)
        store.record_outcome("t", case.case_id, {"resolved": resolved})


def measure(kind: str, n: int, runs: int) -> dict:
    used = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(runs):
            store = HumanDecisionStore(os.path.join(tmp, f"{kind}_{n}_{seed}.db"))
            _history(store, kind, n, seed)
            report = WorkflowWorldModel(LOAN, store.trainable("t", workflow="loan_hardship")).report()
            r = report["outcomes"]["resolved"]
            used[r.get("case_model", "action_average") if r["used"] == "this_case" else "action_average"] += 1
    return {"setting": kind, "cases": n, "runs": runs, "used": dict(sorted(used.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()
    started = time.time()
    results = [
        measure("noise", 60, args.runs),  # below the neural network's minimum: the linear model alone
        measure("noise", 200, args.runs),  # both challengers
        measure("either-but-not-both", 200, args.runs),
    ]
    for r in results:
        print(json.dumps(r))
    print(f"seconds: {time.time() - started:.0f}")


if __name__ == "__main__":
    main()
