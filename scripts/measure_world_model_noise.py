"""How often the world model's case models get through on pure noise, and how often they find a real pattern.

Builds many made-up loan_hardship histories and counts, for the `resolved` outcome, which model the world model ends up
using:
- noise: outcomes are coin flips, unrelated to the case. Any case model used here got through by luck.
- either-but-not-both: a plan resolves when exactly one of two facts holds. A straight line cannot separate that, so
  only the neural network can find it.

With --encoder, the cases carry the AI-made loan messages and the world model reads them through that text encoder
(local files only):
- noise with messages: outcomes are still coin flips.
- said in the message: a plan resolves when the message states a hardship, and every fact is "unknown", so only the
  message tells. Those messages come from small phrase lists, so this shows the path works, not how well real
  messages would be read.

    python scripts/measure_world_model_noise.py                # 100 histories per setting
    python scripts/measure_world_model_noise.py --runs 20
    python scripts/measure_world_model_noise.py --encoder sentence-transformers/all-MiniLM-L6-v2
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOAN = load_pack(os.path.join(EXAMPLES_DIR, "loan_hardship.json"))
MESSAGES = os.path.join(ROOT, "research", "datasets", "ai_made_loan_hardship_train.jsonl")
PLAN, DECLINE = "offer_payment_plan", "decline_plan"
FACTS = ("wants_more_time", "hardship_stated", "disputes_debt")


def _history(store, kind: str, n: int, seed: int, messages=None) -> None:
    rng = random.Random(seed)
    picked = rng.sample(messages, n) if messages else [None] * n
    for message in picked:
        if message is None:
            facts = {"wants_more_time": rng.choice(["yes", "no"]), "hardship_stated": rng.choice(["yes", "no"]), "disputes_debt": "no"}
            text = "About my loan."
        elif kind == "said-in-the-message":
            facts, text = {f: "unknown" for f in FACTS}, message["text"]
        else:
            facts, text = {f: message[f] for f in FACTS}, message["text"]
        if kind == "either-but-not-both":
            action, resolved = PLAN, (facts["wants_more_time"] == "yes") != (facts["hardship_stated"] == "yes")
        elif kind == "said-in-the-message":
            action, resolved = PLAN, message["hardship_stated"] == "yes"
        else:
            action, resolved = rng.choice([PLAN, DECLINE]), rng.random() < 0.5
        case = store.create(
            tenant_id="t", workflow="loan_hardship", text=text,
            details={"records": {"balance": rng.uniform(100, 5000), "days_overdue": 20, "plans_last_year": 0}},
            assessment={"facts": {k: {"answer": v} for k, v in facts.items()}, "injection_signals": []},
            proposed_action=action, training_allowed=True,
        )
        store.decide("t", case.case_id, action, "op@key:k", None)
        store.record_outcome("t", case.case_id, {"resolved": resolved})


def measure(kind: str, n: int, runs: int, messages=None, embed=None, encoder=None) -> dict:
    used = Counter()
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(runs):
            store = HumanDecisionStore(os.path.join(tmp, f"{kind}_{n}_{seed}.db"))
            _history(store, kind, n, seed, messages)
            model = WorkflowWorldModel(LOAN, store.trainable("t", workflow="loan_hardship"), embed, encoder)
            r = model.report()["outcomes"]["resolved"]
            used[r.get("case_model", "action_average") if r["used"] == "this_case" else "action_average"] += 1
    return {"setting": kind, "cases": n, "runs": runs, "reads_text": encoder, "used": dict(sorted(used.items()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--encoder", help="a sentence-transformers model in the local cache, to read the messages")
    args = parser.parse_args()
    started = time.time()
    if args.encoder:
        from sentence_transformers import SentenceTransformer

        with open(MESSAGES, encoding="utf-8") as f:
            messages = [json.loads(line) for line in f]
        model = SentenceTransformer(args.encoder, device="cpu", local_files_only=True)
        texts = [m["text"] for m in messages]
        vectors = dict(zip(texts, model.encode(texts, batch_size=64)))
        reading = {"messages": messages, "embed": lambda t: vectors[t], "encoder": args.encoder}
        results = [
            measure("noise", 60, args.runs, **reading),
            measure("noise", 200, args.runs, **reading),
            measure("said-in-the-message", 200, args.runs, **reading),
        ]
    else:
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
