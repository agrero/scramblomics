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

Atom coordinates
----------------

The ESMFold adapter keeps all valid heavy-atom coordinates. Hugging Face
Transformers 4.48.3 returns atom14 positions by structure-module iteration,
plus an atom37-to-atom14 mapping and atom37 existence mask. The adapter selects
the final structure-module iteration, maps to standard atom37 names, and packs
only atoms marked as existing into :class:`protein_scramble.models.StructureRecord`.
Padding is therefore not stored as an atom. pLDDT remains one value per residue
and pTM remains one value per structure. ``StructureRecord.ca_coordinates``
and ``StructureRecord.backbone_coordinates`` derive residue-aligned CA and
N/CA/C/O views for analyses that need them. The pinned model output contract is
visible in the `Transformers 4.48.3 source <https://github.com/huggingface/transformers/blob/v4.48.3/src/transformers/models/esm/modeling_esmfold.py>`_.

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
FASTA instead. The default 512-token budget, one recycle, chunk size 64, and
FP32 mode match the existing V100 validation wrapper. Keep FP32 for Transformers
4.48.3: a real GPU test showed that converting the model to FP16 can make its
pTM computation fail. Increase the token budget only after a representative
job completes without failures.

Resumable single-node jobs
--------------------------

``scripts/predict_esmfold.py`` is the single-node runner. It reads the stable
input order, fingerprints IDs and sequences, claims bounded batches from the
shared ledger, and writes complete structures to a job-owned Zarr shard. The
structure row is committed before the ledger marks its sequence successful.
If a job ends in the shard-append/check-in window, its pending reconciliation
blocks new registrations and pauses new claims until the finished shard is
audited and any unique orphan row is adopted. Jobs can be submitted repeatedly
against the same input and run root; finished predictions and live claims are
skipped. The default deadline comes from Slurm's ``SLURM_JOB_END_TIME`` and the
runner stops taking new claims before the configured time reserve.
Within that reserve, the final shard audit is time bounded and leaves at least
five seconds, or 20% of the configured reserve up to 60 seconds, for report
publication and process cleanup. Startup reconciliation also preserves the
configured prediction reserve before the job begins claiming work.

The run root contains ``ledger/``, ``structures/``, and ``reports/``. Set
``INPUT_PATH`` and ``RUN_ROOT`` when submitting
``scripts/expanse_esmfold_prediction.sbatch``::

    PROJECT_ROOT="/expanse/lustre/projects/utk154/$USER"
    INPUT_PATH="$PROJECT_ROOT/sequences.parquet" \
    RUN_ROOT="$PROJECT_ROOT/prediction-run" \
    sbatch --constraint=lustre scripts/expanse_esmfold_prediction.sbatch

The command writes its report before returning a nonzero status for terminal
sequence failures or a failed shard audit. A job that stops at its time reserve
with pending sequences exits normally; a later submission can claim that work.
Terminal failures are left visible in ``failed_index_ranges``. To intentionally
retry them, use the same input and run root before submitting another job::

    python scripts/retry_failed_predictions.py \
        --input "$PROJECT_ROOT/sequences.parquet" \
        --run-root "$PROJECT_ROOT/prediction-run"

This resets only terminal failure rows to pending. It refuses to run during
compaction or while any finished shard still needs reconciliation.

The input must remain identical in ID/sequence order for subsequent jobs. Run
``scripts/audit_prediction_run.py --input ... --run-root ...`` to compare
ledger successes with shard rows. A job report lists counts and compressed
half-open input-index ranges for pending, claimed, and terminally failed work;
use those indices against the stable input file to identify exact sequences.
For large collections, use Parquet input: the runner reads indexed Arrow
batches on demand and keeps only two batches of up to 8,192 rows cached,
instead of materializing millions of Python sequence records in each job.
Profile the stable input before an HPC run with
``python scripts/profile_sequence_input.py --input ... --max-tokens 512``.
The report includes length percentiles and the count above the batching
budget. Those long sequences are predicted individually; the token budget does
not truncate them.
The examples use the project Lustre layout documented by SDSC,
``/expanse/lustre/projects/${SLURM_JOB_ACCOUNT}/${USER}``, with ``utk154`` as
the account currently configured in these wrappers. Lustre is not a software
requirement; choose a shared path that is writable and has adequate capacity.
Confirm access before submitting.
On Expanse, the profiler has a CPU-only wrapper for the ``debug`` partition.
It requests 30 minutes and no GPU. For an input on Lustre, add the Lustre
constraint; omit it for a shared home/NFS input::

    INPUT_PATH="$HOME/repos/scramblomics/data/test-fixtures/sequences.parquet" sbatch scripts/expanse_sequence_profile.sbatch
    INPUT_PATH="/expanse/lustre/projects/utk154/$USER/sequences.parquet" sbatch --constraint=lustre scripts/expanse_sequence_profile.sbatch

The JSON report is written to ``sequence-profile-<job-id>.out`` in the submit
directory. Override ``MAX_TOKENS`` or ``ENV_NAME`` through the submission
environment when needed. These wrappers print the detected filesystem type
and full path in the Slurm output. Lustre is not a software requirement; when
you choose a Lustre path, submit with ``sbatch --constraint=lustre`` so the
allocated node has the mount. SDSC documents home as a 100 GB source-code
filesystem rather than a high-throughput data location, so use suitable
shared storage for large prediction output.

The Expanse wrapper starts with a 512-token budget, one recycle, chunk size 64,
and FP32, matching the existing V100 validation defaults. ``MAX_TOKENS``,
``NUM_RECYCLES``, and ``CHUNK_SIZE`` can be adjusted after a representative GPU
run.

Aβ42 triplet-permutation pilot
------------------------------

``scripts/generate_ab42_triplet_permutations.py`` splits the supplied Aβ42
sequence into fourteen consecutive three-residue blocks. It samples
permutations of those blocks, keeping each block intact so every generated
sequence remains 42 residues long. The original ordering is excluded. The
Parquet includes ``sequence_id`` and ``sequence`` for the prediction runner,
plus ``permutation_rank`` and ``triplet_order`` for traceability. Generate the
agreed 1,000-sequence pilot with:

.. code-block:: console

   python scripts/generate_ab42_triplet_permutations.py \
       --output data/test-fixtures/ab42-triplet-pilot.parquet \
       --count 1000 --seed 42

To generate a later sample without reusing ranks from previous samples, pass
each earlier generator output using a repeated ``--exclude`` option. Generate
sample files serially. Use one fixed input and run root for all jobs that
continue the same pilot; each new sample file requires a new run root because
the prediction ledger fingerprints input contents and order.

The two-GPU debug pilot submission is:

.. code-block:: console

   INPUT_PATH="$PWD/data/test-fixtures/ab42-triplet-pilot.parquet" \
   RUN_ROOT="$HOME/phase10-ab42-pilot" \
   sbatch --partition=gpu-debug --gpus=2 --time=00:30:00 \
       scripts/expanse_esmfold_prediction.sbatch

The prediction wrapper detects visible GPUs and starts one worker per GPU.
If the debug job reaches its deadline with pending input, resubmit the same
Parquet and ``RUN_ROOT`` to continue the pilot. Use the measured sustained
rate to set production batch sizes.

The two-GPU pilot completed 1,000 sequences in 92.97 seconds (10.756
sequences/second). The four-GPU production wrapper uses a linear 2x estimate
and a 25% safety margin, giving a planning rate of 16.134 sequences/second.
With a 15-minute shutdown reserve in a 48-hour job, that is approximately
2,773,415 predictions. This is a capacity estimate; the job report gives the
actual completed count and any pending work.

The production wrapper now generates and tracks each sample itself. Set
``CAMPAIGN_ROOT`` to a persistent shared directory on the storage allocation
with the needed capacity::

   CAMPAIGN_ROOT="/path/on/your/3TB/allocation/ab42-campaign" \
       sbatch scripts/expanse_ab42_production.sbatch

On the first submission for a batch ID, the wrapper creates a 2,773,415-row
Parquet under ``CAMPAIGN_ROOT/inputs/``. It excludes the pilot and all prior
batch Parquets. The corresponding prediction ledger and shards go under
``CAMPAIGN_ROOT/runs/``. Re-submit with the same campaign root and batch ID to
resume unfinished work; the input and run root remain stable. To start the
next sample, increment ``BATCH_ID`` (the default is 1). Batch IDs must be
sequential so every earlier Parquet can be excluded. ``BATCH_SIZE`` can
override the estimated count, and ``BASE_SEED`` controls the reproducible
seed series. Keep ``BATCH_SIZE`` unchanged when resubmitting a batch ID; the
wrapper checks the saved row count. The generator writes Parquet in bounded
row groups.

The wrapper requests Expanse's ``gpu`` partition, four GPUs, and 48 hours. It
reserves the final 15 minutes for output publication, reconciliation, and
reporting. The generator runs at job startup, so its time also counts toward
the allocation; the runner then uses the scheduled Slurm deadline to stop
claiming work before the reserve.

For a GPU-backed end-to-end check without preparing an input file, submit the
smoke wrapper with a writable shared test root::

    BASE_RUN_ROOT="$HOME/phase10-smokes" sbatch scripts/expanse_esmfold_prediction_smoke.sbatch

It writes two deterministic short sequences under a job-specific run root,
predicts them with the production entry point, and runs the independent shard
audit. Keep the generated run root for inspection until the smoke passes.

The SDSC shared-filesystem claim probe has completed on NFS; verify cross-job
disjoint claims from the per-job JSON reports. The ESMFold smoke test passed on
an Expanse V100 with the pinned Transformers 4.48.3 environment. Run the
GPU-free Zarr storage probe on the target shared filesystem before
production-scale predictions. Claims
whose Slurm owners have terminal accounting states are reclaimed at startup;
unknown states fall back to deadline plus grace. A stale short-lived lock can
be recovered with ``scripts/recover_prediction_lock.py`` after verifying its
Slurm owner has ended. Finished job shards can be merged later with
``scripts/compact_prediction_shards.py``; prediction jobs are prevented from
registering during compaction.
