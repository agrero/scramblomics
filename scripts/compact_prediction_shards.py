#!/usr/bin/env python3
"""Compact finished prediction shards into one active Zarr shard."""

import argparse
import json

from protein_scramble.hpc_runner import compact_prediction_run, read_sequence_input


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="same stable input used to create the ledger")
    parser.add_argument("--run-root", required=True)
    parser.add_argument(
        "--discard-staging",
        action="store_true",
        help="discard an interrupted pre-publication compaction after confirming no writer is active",
    )
    args = parser.parse_args()
    result = compact_prediction_run(
        read_sequence_input(args.input),
        run_root=args.run_root,
        discard_staging=args.discard_staging,
    )
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
