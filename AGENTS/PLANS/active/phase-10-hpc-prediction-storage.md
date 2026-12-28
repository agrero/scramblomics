# Phase 10 — Resumable HPC Prediction and Complete Structure Storage

## Goal

Run prediction as independent single-node Slurm jobs that safely divide a
shared sequence backlog, respect each job's wall-time limit, report unfinished
sequences, and persist complete ESMFold atom predictions without creating a
directory containing one loose file per structure.

Each job should be able to run after any number of earlier jobs. A sequence
must not be predicted when it is already complete or actively claimed by
another job. Abandoned claims must be recoverable. The design supports one or
more GPUs on a single node; multi-node model execution is out of scope.

## Existing plans and implementation

Already described in project plans/design:

- ESMFold prediction, persistent workers, token-aware batching, OOM splitting,
  and per-sequence success/failure manifests (`phase-04` finished plan and
  `docs/prediction.rst`).
- Atomic outputs and resumable prediction manifests (`AGENTS/DESIGN.md`).
- Zarr as canonical coordinate storage, variable-length offsets, chunked
  selective reads, metadata, masks, confidence, and optional full-atom data
  (`REWRITE_PLAN.md`, structure-storage section).
- Per-job/worker-batch-aligned storage writes (`AGENTS/DESIGN.md`).
- PDB/mmCIF as selected, on-demand exports, not permanent prediction files.
- No overwriting completed predictions (`AGENTS/AGENTS.md`).

Implemented today:

- `ESMFoldPredictor` converts model output to one CA coordinate per residue in
  `src/protein_scramble/prediction.py`.
- `PredictionWorker` batches, retries OOMs by splitting, and returns manifest
  entries, but has no persistence or wall-time budget.
- `GPUWorkerPool` starts persistent child workers per device on one host; it
  does not coordinate separate Slurm jobs.
- `PredictionManifest` is append-only JSONL and avoids appending over an
  existing success, but read/check/append is not an atomic multi-job claim.
- `ZarrStructureStore` writes float32 coordinates and a JSON index, but
  `write()` opens the store in replacement mode and rewrites the selected
  store. It is not a concurrent append target and is not called by prediction.
- The Slurm validation script measures prediction and writes a JSON report,
  but intentionally does not save predicted structures.
- `environment.yml` pins PyTorch 2.5.1+cu121 and Transformers 4.48.3. Verify
  the actual output contract for this installed version rather than assuming
  an atom mapping.

## Agreed direction from user feedback

- Avoid requiring a database service. Start with files under one configurable
  run root, intended to be `/data/<project-or-run>/` on the production host.
  The current development machine is not that host, so implementation and
  tests must accept an explicit root path rather than assume `/data` exists.
- There are approximately 3.8 million input sequences. A job can run for up
  to 48 hours. Read the Slurm deadline and reserve time for orderly output
  publication, ledger reconciliation, and shutdown.
- Use a rudimentary retry policy for sequence-specific prediction failures.
  Repeated errors across different sequences in a short window indicate a
  systemic problem and should stop the job. Infrastructure failures stop the
  job immediately.
- Keep prediction, claim, and completion state in the ledger, and provide a
  way to check the ledger's accuracy against committed structure output.
- Shards may be sized by job or by a fixed sequence count. Choose the simplest
  layout that avoids excessive filesystem metadata operations and allows
  selective reads. Compaction/maintenance is a separate runnable operation.
- A constant heartbeat is not required by default. Prefer batch claims tied
  to a Slurm job ID/deadline, clean release of unfinished claims on shutdown,
  and recovery of claims whose owning jobs are no longer active.

## Design decisions and constraints

1. **Filesystem ledger coordination.** Use a filesystem-only ledger unless
   deployment checks show it cannot safely coordinate jobs. Claim updates must
   still be atomic; simultaneous submissions can overlap even if uncommon.
   Keep coordination operations short, and avoid one loose claim file per
   sequence. Choose a bounded-partition ledger representation that can select
   pending work without scanning millions of paths on every job. Validate
   atomicity and visibility on the SDSC filesystem.
2. **Claim lifecycle without constant heartbeats.** Claims record owner Slurm
   job ID and expected deadline. A job explicitly releases unprocessed claims
   on clean shutdown. A later job checks whether owners are still active and
   reclaims work from completed/failed jobs. Define conservative recovery for
   node/process loss and scheduler query failure. Add periodic renewal only if
   required by the selected recovery method.
3. **Work selection and retry.** Claim bounded batches of pending IDs; skip
   successes and live claims. Stop claiming before the Slurm deadline with a
   configurable reserve. Retry sequence-specific failures a bounded number of
   times. Track failures across distinct IDs in a configurable short time
   window and fail the job when the threshold indicates a systemic problem.
   Infrastructure, coordinator, and storage failures are fatal.
4. **Durable state.** Commit structure output before marking a sequence
   successful. Store status, attempts, timestamps, errors, model settings, and
   storage location in the ledger/catalog. Reconciliation must recover a crash
   between output commit and status update; the inverse ordering is forbidden.
5. **Storage layout.** Avoid a huge flat directory and concurrent writes into
   one mutable Zarr group. Start by evaluating job-owned Zarr shards plus a
   compact ledger/catalog. Do not make one loose file per prediction canonical.
   See the illustrative layout below. Confirm Zarr chunk/file behavior on the
   installed version and SDSC filesystem before setting shard sizes.
6. **Complete ESMFold output schema.** Preserve valid atom positions, atom
   masks, residue/atom mappings, confidence, pTM, sequence identity, and model
   provenance. Do not store padding as real atoms. Preserve float32 coordinates
   unless benchmarking justifies another type. Keep derived CA/backbone views
   for existing analyses.
7. **Job reporting.** Write a per-run report with completed, failed,
   unattempted, skipped/already-complete IDs (or scalable ID lists/files),
   output locations, attempts, elapsed time, and reasons. Make unfinished work
   straightforward for the next job to pick up.
8. **Ledger reconciliation.** Provide an audit operation that compares
   successful ledger entries with shard contents and reports missing outputs,
   orphaned structures, stale claims, and duplicate IDs. Run it at job end
   within the reserved time; allow it to be run independently for repair or
   confidence checks.

## Illustrative on-disk layout

This proposal makes the storage discussion concrete; it is not a finalized
schema. All data lives under one configured parent, for example
`/data/scramblomics/<run-name>/` on the production host:

```text
/data/scramblomics/<run-name>/
  inputs/
    sequences.parquet                 # stable IDs and sequences
  ledger/
    state-000.parquet                 # bounded ledger partition
    state-001.parquet
    ...                               # no per-sequence files
    coordination.lock                # short-lived coordination primitive, if needed
  structures/
    shard-job-<slurm-job-id>-000.zarr # many structures per shard
    shard-job-<slurm-job-id>-001.zarr # optional additional shard
  reports/
    job-<slurm-job-id>.json           # run summary and unfinished work
  maintenance/
    compaction-report-<timestamp>.json
```

The ledger/catalog maps each sequence ID to status, attempt count, current
owner, timestamps, output shard and structure offset, and latest error. Under
the coordination protocol, a job claims a bounded set, writes structures to
its own shard, safely publishes the output, then marks those IDs successful.
The ledger is authoritative only after output commit. An audit compares ledger
rows to shard contents. The exact ledger format remains open: Parquet alone is
not a concurrent transaction mechanism, so updates need a proven short-lived
lock/single-writer protocol or immutable-partition publication.

At approximately 3.8 million sequences, the layout groups records into
bounded partitions and shards. One shard per job is the simplest first option;
multiple shards per job may limit shard size and recovery cost. A separate
compaction operation can later combine small shards and update the catalog
safely.

## Proposed implementation sequence

### 10.1 Confirm storage and coordination constraints

- Before implementing storage or the job runner, build a tiny standalone
  filesystem coordination probe that uses atomic exclusive lock creation
  (create only if absent) and a tiny synthetic ledger. Start several
  independent processes together; each must acquire the lock in turn, claim a
  bounded set, and record ownership before releasing the lock.
- Run the probe first on the development filesystem, then as a small SDSC
  multi-process/multi-job smoke test using the intended shared `/data` path.
  Confirm only one lock winner at a time, no sequence is claimed twice, and
  ledger updates become visible to all participants. A local pass is not
  evidence that the SDSC filesystem has the same guarantees.
- Make the probe easy to run without ESMFold, GPUs, or the production input
  collection. It should print a clear pass/fail summary and preserve a small
  diagnostic report showing process/job IDs and claimed sequence IDs.
- If exclusive creation or visibility fails on SDSC, stop dependent
  implementation and select a coordination primitive SDSC supports.
- Document the ~3.8 million sequence count, structure-size distribution,
  quotas, metadata-operation behavior, shared visibility, and Slurm deadline
  discovery.
- Configure the production root under `/data`; accept a different explicit
  root for development and tests.
- Confirm supported Zarr behavior and ESMFold tensor/mask mapping in the
  configured Transformers 4.48.3 environment.
- Select ledger coordination and shard layout before implementing concurrency.

### 10.2 Extend structure records and model conversion

- Represent all valid ESMFold atom coordinates and per-atom/per-residue
  identity without confusing padding with atoms.
- Preserve confidence, model scores, and model revision/settings.
- Add derived CA and backbone extraction for downstream consumers.
- Keep the existing mock/model adapter boundary usable.

### 10.3 Implement sharded structure storage

- Write job-owned Zarr shards with chunking suited to batch writes and
  selective structure reads; safely publish committed shards or entries.
- Add a durable catalog/index that locates a sequence in a shard without
  listing a directory containing every structure.
- Define validation, restart, partial-shard, and compaction behavior.
- Keep compaction independently runnable and never overwrite committed success.

### 10.4 Implement atomic claims and resumable job runner

- Claim pending IDs in bounded batches and protect claims from concurrent jobs.
- Use batch claims without mandatory constant heartbeat; reconcile claims
  whose Slurm jobs have ended and recover abandoned work safely.
- Observe the Slurm deadline, stop claiming with a configurable reserve, and
  finish writes, ledger reconciliation, report writing, and shutdown before it.
- Retry sequence-specific errors under a bounded policy; stop immediately on
  infrastructure failures or a configured burst of errors across distinct
  sequences.
- Leave failed/unattempted records visible for later runs.

### 10.5 Reporting, entry point, and operations documentation

- Add a runnable Slurm-oriented entry point with input, run root, time reserve,
  retry/health threshold, and device options.
- Emit a machine-readable run report and concise human-readable summary.
- Add independent ledger audit/reconciliation and shard-compaction commands.
- Document repeated submissions, interruption recovery, status inspection,
  shard/catalog use, and selective structure export.

## Tests and validation requirements

Add focused tests for the new behavior, including:

- A standalone, GPU-free lock/checkout smoke test runnable against a supplied
  directory path.
- A synchronized multi-process test where contenders race to claim synthetic
  IDs; assert that live claims are disjoint, every ID is claimed at most once,
  lock ownership is exclusive, and all IDs are eventually accounted for.
- A failure-path test for lock contention/timeout and a test that a crashed
  claimant's work is recoverable under the chosen stale-job policy.
- A deployment smoke test on the SDSC shared filesystem before storage or job
  runner work is treated as ready; document the observed result and filesystem
  path class.
- Full-atom conversion preserves valid atoms, masks, residue mapping,
  confidence, and scores for variable-length batches.
- CA/backbone views derived from full-atom records match expected coordinates.
- Shard write/read round-trip preserves full atom data and float32 coordinates.
- Selective reads do not load unrelated structure coordinates.
- A partial/interrupted shard is not reported as a successful prediction.
- Concurrent claimers never own the same sequence claim.
- Successful and live-claimed IDs are skipped; claims from completed/failed
  jobs are recoverable under policy.
- A job stops claiming before the Slurm deadline reserve and reports
  unfinished IDs.
- A later job completes remaining work without duplicating successful
  predictions.
- Sequence failures retain reasons and follow retry policy; a cross-sequence
  failure burst trips the health threshold; infrastructure failures stop the
  job immediately.
- Ledger audit detects success rows without structures, structures without
  success rows, stale claims, and duplicate IDs.
- Existing prediction, storage, analysis, and fixture workflows remain
  compatible or are migrated with explicit documentation.

Use mocked models and temporary stores for core tests. Add optional real ESMFold
and cluster-filesystem checks for deployment validation; do not require the
large production dataset or GPU for the unit suite.

For the first coordination-probe increment, add `tests/integration/test_filesystem_claim_probe.py` with:

- `test_claim_probe_competing_processes_never_claim_same_ids`
- `test_claim_probe_lock_timeout_is_reported`
- `test_claim_probe_checkin_rejects_claim_owned_by_another_worker`

## Acceptance criteria

- Independent single-node jobs repeatedly drain a shared backlog without
  duplicate live work or overwriting completed predictions.
- Jobs honor the Slurm deadline reserve, report completed/failed/unattempted
  work, and can be followed safely by another job.
- Complete ESMFold atom predictions and mapping/mask metadata are preserved in
  canonical storage; CA-only structures are derived views.
- Storage avoids a flat per-structure file directory and supports selective
  reads without scanning/loading the collection.
- A crash cannot leave success state pointing at missing/partial output;
  abandoned claims are reclaimable.
- Ledger reconciliation verifies or reports mismatches with shard contents.
- Filesystem-only coordination is used if it passes atomicity and visibility
  checks; no database service is a prerequisite.
- The standalone checkout probe passes on the target SDSC shared filesystem
  before dependent prediction/storage implementation proceeds.
- The coordination and storage semantics are validated on the target SDSC
  filesystem before production-scale submission.

## Open questions

- Which SDSC filesystem path under `/data` will hold the run root, and what
  atomicity/visibility guarantees does it provide? Use a configurable
  substitute path on the current development host.
- What is the structure-size distribution and what file-count/quota limits
  apply for approximately 3.8 million sequences?
- Should the initial policy use one shard per Slurm job or fixed
  sequence-count/byte-size shards within each job?
- What initial retry count/backoff and distinct-sequence failure threshold
  should be used?
- Does Transformers 4.48.3 on Expanse expose atom14 positions and masks in the
  expected form, and should canonical storage preserve atom14 plus mapping or
  expand to atom37 plus mask?

## Progress

- Implemented the first standalone filesystem checkout probe in
  `scripts/probe_filesystem_claims.py` and its small synthetic ledger helper.
- Added `scripts/expanse_filesystem_claim_probe.sbatch` for two-job testing on
  Expanse `gpu-debug`, plus a guide covering the shared root and submission.
- A local four-process probe and a manual two-invocation concurrent probe
  passed on the development filesystem. The target SDSC shared-filesystem
  validation remains outstanding and is still the gate before dependent work.
- Added GPU-free integration tests and the probe guide. The integration test
  file could not be run in this environment because `pytest` is not installed;
  direct CLI smoke runs passed with Python 3.
