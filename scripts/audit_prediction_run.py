#!/usr/bin/env python3
"""Audit ledger success locations against their committed Zarr shard rows."""

import argparse
import json

from protein_scramble.hpc_runner import audit_prediction_run, read_sequence_input


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--repair", action="store_true", help="adopt uniquely matching orphan rows from finished/expired jobs")
    args = parser.parse_args()
    result = audit_prediction_run(read_sequence_input(args.input), run_root=args.run_root, repair=args.repair)
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
