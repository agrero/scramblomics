ESMFold prediction
==================

The prediction service is designed around one persistent model instance per
GPU worker. Importing :mod:`protein_scramble.prediction` does not import torch,
load weights, or require CUDA. A model-enabled environment supplies an injected
loader to :class:`protein_scramble.prediction.ESMFoldPredictor`.

:func:`protein_scramble.prediction.load_esmfold_model` is the concrete standard
loader. It uses Hugging Face's ``EsmForProteinFolding`` and tokenizer, caches
weights under the configured cache directory, moves the model to its assigned
device once, and records model/runtime settings through
:class:`protein_scramble.prediction.ESMFoldSettings`.

Batching
--------

:class:`protein_scramble.prediction.LengthAwareBatcher` groups sequences by
length under a hard token budget. A sequence longer than the budget is sent as
a single batch so it is never silently dropped. The worker returns manifest
entries in the same order as the input records even though internal batches are
length sorted.

Reliability
-----------

:class:`protein_scramble.prediction.PredictionWorker` loads its predictor once,
routes every batch to its configured device, splits simulated or real
out-of-memory batches recursively, and records failures per sequence. The
append-only :class:`protein_scramble.manifest.PredictionManifest` makes
successful entries resumable and refuses to overwrite them.

The included :class:`protein_scramble.prediction.MockPredictor` exercises this
contract without a GPU or model download.

Multi-GPU execution
-------------------

:class:`protein_scramble.prediction.GPUWorkerPool` starts one persistent child
process per configured device. Each process loads its predictor once and serves
multiple tasks through a queue. Each request is sharded across all configured
devices and results are restored to input order. The predictor factory must be pickleable and
accept a device string; a production factory should call
:meth:`protein_scramble.prediction.ESMFoldPredictor.from_pretrained` inside the
child process.

Benchmarking
------------

:func:`protein_scramble.benchmark.benchmark_predictor` records sequences per
hour, elapsed time, failure rate, and optional GPU utilization and peak-VRAM
telemetry supplied by the deployment environment.

V100 validation job
-------------------

The repository includes ``scripts/validate_esmfold.py`` and
``scripts/expanse_esmfold_validation.sbatch`` for a first real-GPU validation
on an Expanse four-V100 node. The job first warms every worker so model-load
time is reported separately, then measures the full panel and writes a JSON
report containing success/failure counts, residues per second, sequences per
hour, settings, and per-sequence manifest entries::

    sbatch scripts/expanse_esmfold_validation.sbatch

The default panel contains deterministic proteins of 64, 128, 256, 384, and
512 residues. Supply ``--input sequences.fasta`` to benchmark a representative
FASTA instead. The default 512-token budget and FP16 mode are intentionally
conservative for 32 GB V100 GPUs; increase the budget only after the first job
completes without failures.
