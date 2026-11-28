#!/usr/bin/env python3
"""CLI utility to verify tamper-evident hash-chained audit trails for CDM-1 agent runs."""

import os
import sys
import glob
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from cdm.execution.audit import AuditTrailManager


def main() -> int:
    default_dir = os.path.join(os.environ.get("CDM_DATA_DIR", "experiments"), "agent_runs")
    parser = argparse.ArgumentParser(description="Verify CDM-1 hash-chained agent audit trails.")
    parser.add_argument("--audit-dir", default=default_dir, help="Directory containing run_*.jsonl and audit_heads.sqlite")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--run-id", help="Verify a single run ID")
    group.add_argument("--all", action="store_true", help="Verify all runs in audit-dir")
    args = parser.parse_args()

    mgr = AuditTrailManager(audit_dir=args.audit_dir)

    if args.run_id:
        run_ids = [args.run_id]
    else:
        files = sorted(glob.glob(os.path.join(args.audit_dir, "run_*.jsonl")))
        run_ids = [os.path.basename(f)[4:-6] for f in files]

    if not run_ids:
        print(f"No audit logs found in {args.audit_dir}.")
        return 1

    all_ok = True
    for rid in run_ids:
        ok, issues = mgr.verify_run(rid)
        if ok:
            print(f"[PASS] run_id={rid}")
        else:
            all_ok = False
            print(f"[FAIL] run_id={rid}")
            for iss in issues:
                print(f"  - {iss}")

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
