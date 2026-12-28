#!/usr/bin/env python3
"""Run a small, repeatable ESMFold throughput validation on a Slurm node.

The script deliberately measures inference separately from model startup.  It
uses one persistent worker per visible CUDA device, so it matches the intended
production execution model without writing structure data to disk.

Examples
--------
Use the built-in panel on all GPUs allocated by Slurm::

    python scripts/validate_esmfold.py --output validation.json

Benchmark a FASTA file with a conservative V100 token budget::

    python scripts/validate_esmfold.py --input sequences.fasta \
        --max-tokens 512 --output validation.json
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import partial
import json
import platform
from pathlib import Path
from time import perf_counter
from typing import Iterable

from protein_scramble import (
    ESMFoldPredictor,
    ESMFoldSettings,
    GPUWorkerPool,
    PredictionManifestEntry,
    PredictionStatus,
    SequenceRecord,
    read_fasta,
)

# debugging
import sys


_PANEL_LENGTHS = (64, 128, 256, 384, 512)
_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def validation_panel(lengths: Iterable[int] = _PANEL_LENGTHS) -> tuple[SequenceRecord, ...]:
    """Create deterministic sequences spanning useful V100 test lengths."""

    records = []
    for index, length in enumerate(lengths):
        if length < 1:
            raise ValueError("validation lengths must be positive")
        sequence = (_AMINO_ACIDS * ((length // len(_AMINO_ACIDS)) + 1))[:length]
        records.append(SequenceRecord(f"validation-{index:02d}-{length}", sequence))
    return tuple(records)


def _make_predictor(settings: ESMFoldSettings, device: str) -> ESMFoldPredictor:
    """Build one predictor inside a spawned GPU worker."""

    return ESMFoldPredictor.from_pretrained(settings, device=device)


def _entry_json(entry: PredictionManifestEntry) -> dict[str, object]:
    """Convert a manifest entry into JSON-safe values."""

    result = asdict(entry)
    result["status"] = entry.status.value
    return result


def _devices(requested: str) -> tuple[str, ...]:
    """Resolve ``auto`` to Slurm-visible logical CUDA devices."""

    if requested != "auto":
        devices = tuple(item.strip() for item in requested.split(",") if item.strip())
        if not devices:
            raise ValueError("--devices must contain at least one device")
        return devices
    import torch

    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("no CUDA devices are visible; request GPUs through Slurm")
    return tuple(f"cuda:{index}" for index in range(count))


def _records(args: argparse.Namespace) -> tuple[SequenceRecord, ...]:
    """Load user input or construct the built-in validation panel."""

    if args.input is not None:
        records = tuple(read_fasta(args.input))
        if not records:
            raise ValueError(f"FASTA file contains no records: {args.input}")
        return records
    return validation_panel(args.lengths)


def run(args: argparse.Namespace) -> dict[str, object]:
    """Execute warm-up and timed inference, returning a JSON-ready report."""

    records = _records(args)
    
    print(f"DEBUG argv={sys.argv!r}", file=sys.stderr, flush=True)
    print(f"DEBUG parsed devices={args.devices!r}", file=sys.stderr, flush=True)
    
    devices = _devices(args.devices)
    settings = ESMFoldSettings(
        cache_dir=args.cache_dir,
        num_recycles=args.num_recycles,
        chunk_size=args.chunk_size,
        precision=args.precision,
    )
    factory = partial(_make_predictor, settings)

    started = perf_counter()
    with GPUWorkerPool(
        devices,
        factory,
        max_tokens=args.max_tokens,
        model_settings=settings.as_dict(),
    ) as pool:
        # One record per worker is enough to force every worker to load its model.
        warmup_records = records[: len(devices)]
        warmup_started = perf_counter()
        warmup_results = pool.predict(warmup_records)
        warmup_seconds = perf_counter() - warmup_started

        measured_started = perf_counter()
        results = pool.predict(records)
        measured_seconds = max(perf_counter() - measured_started, 1e-12)
    total_seconds = perf_counter() - started

    successes = sum(result.status is PredictionStatus.SUCCESS for result in results)
    failures = len(results) - successes
    residues = sum(len(record.sequence) for record in records)
    report = {
        "benchmark": "esmfold",
        "devices": list(devices),
        "device_count": len(devices),
        "sequence_count": len(records),
        "residue_count": residues,
        "success_count": successes,
        "failure_count": failures,
        "failure_rate": failures / len(records) if records else 0.0,
        "warmup_seconds": warmup_seconds,
        "measured_seconds": measured_seconds,
        "total_seconds_including_model_load": total_seconds,
        "sequences_per_hour": len(records) / measured_seconds * 3600,
        "residues_per_second": residues / measured_seconds,
        "settings": settings.as_dict() | {"max_tokens": args.max_tokens},
        "system": {"platform": platform.platform(), "python": platform.python_version()},
        "warmup_results": [_entry_json(result) for result in warmup_results],
        "results": [_entry_json(result) for result in results],
    }
    return report


def parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""

    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--input", type=Path, help="FASTA input; otherwise use the built-in length panel")
    result.add_argument("--lengths", type=int, nargs="+", default=_PANEL_LENGTHS)
    result.add_argument("--devices", default="auto", help="comma-separated logical devices, or auto")
    result.add_argument("--max-tokens", type=int, default=512)
    result.add_argument("--num-recycles", type=int, default=1)
    result.add_argument("--chunk-size", type=int, default=64)
    result.add_argument("--precision", choices=("float16", "float32"), default="float16")
    result.add_argument("--cache-dir", help="persistent Hugging Face cache directory")
    result.add_argument("--output", type=Path, default=Path("esmfold_validation.json"))
    return result


def main() -> int:
    
    """Run the validation and write the report."""

    args = parser().parse_args()
    
    try: 
        report = run(args)
    
        args.output.parent.mkdir(parents=True, exist_ok=True)
    
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    
        print(json.dumps({key: report[key] for key in (
            "devices", "sequence_count", "success_count", "failure_count",
            "warmup_seconds", "measured_seconds", "sequences_per_hour",
            "residues_per_second",
        )}, indent=2))
    
        print(f"Full report: {args.output}")
    
        return 0 if report["failure_count"] == 0 else 2

    except Exception as exc:
        
        print(f"ERROR: validation failed: {exc}", file=sys.stderr)
        
        traceback.print_exc()

        return 1

if __name__ == "__main__":
    
    raise SystemExit(main())
