#!/usr/bin/env python3
"""Compares the learned world model's predictions with what the audit log says really happened."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cdm.world_model.world_model import LearnedTransitionPredictor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", default=os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), "agent_runs"))
    args = parser.parse_args()
    report = LearnedTransitionPredictor.evaluate(LearnedTransitionPredictor.load_transitions_from_audit(args.audit_dir))
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "evaluated" else 1


if __name__ == "__main__":
    sys.exit(main())
