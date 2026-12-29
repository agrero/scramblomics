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

Implemented before this phase:

- `ESMFoldPredictor` converted model output to one CA coordinate per residue in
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
  shared run root. Lustre is not required by the software: the selected
  path must be shared by the participating jobs and have suitable capacity.
  Expanse home is NFS and documented as a 100 GB source-code filesystem, so it
  can serve small coordination checks but is not the planned production
  structure store. `/data` is not available to this user and must not be
  assumed. The development machine is not Expanse, so implementation and tests
  accept an explicit root path.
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
`/expanse/lustre/projects/<slurm-account>/<user>/scramblomics/<run-name>/` on
Expanse after verifying the location and its quotas:

```text
/expanse/lustre/projects/<slurm-account>/<user>/scramblomics/<run-name>/
  inputs/
    sequences.parquet                 # stable IDs and sequences
  ledger/
    sequence-state.bin                # fixed-width row per input sequence
    ledger.json                       # fingerprint, job registry, cursors
    retry-queue.bin                   # append-only sequence indexes
    errors.jsonl                      # per-attempt errors
    coordination.lock                # short-lived coordination primitive, if needed
  structures/
    job-<slurm-job-id>-<token>.zarr   # appendable, single-writer job shard
  reports/
    job-<slurm-job-id>.json           # run summary and unfinished work
  maintenance/
    compaction-report-<timestamp>.json
```

The fixed-width ledger maps each stable input-order row to status, attempt
count, current owner, output shard and structure offset, and latest error
location. Under
the coordination protocol, a job claims a bounded set, writes structures to
its own shard, safely publishes the output, then marks those IDs successful.
The ledger is authoritative only after output commit. An audit compares ledger
rows to shard contents. The implemented ledger uses fixed-width memory-mapped
state and a short exclusive-create lock; it does not update a Parquet ledger.
The local concurrency probe passed, and the user reports the two-job SDSC
claim probe passed with disjoint claims.

At approximately 3.8 million sequences, the ledger uses one fixed-width row
per input sequence and each job owns one appendable shard. Revisit shard
subdivision only if Expanse measurements show excessive chunk/file counts or
recovery cost. A separate compaction operation can later combine shards and
update the catalog safely.

Capacity planning estimate: a local synthetic Zarr shard with 1,000
42-residue structures and eight atoms per residue occupied 6,424,949 bytes
(about 6.4 KB per structure). Linear scaling to 3.8 million structures is
about 24.4 GB, before filesystem overhead and any retry/duplicate retention.
The fixed-width ledger adds about 103 MB at 27 bytes per sequence. This is a
planning estimate, not measured ESMFold output; actual atom counts, metadata,
sequence count, and retained failed/retried shards should be checked against
the production input and storage quota. It is comfortably below the user's
reported 3 TB capacity if that capacity is available to this run.

## Proposed implementation sequence

### 10.1 Confirm storage and coordination constraints

- Before implementing storage or the job runner, build a tiny standalone
  filesystem coordination probe that uses atomic exclusive lock creation
  (create only if absent) and a tiny synthetic ledger. Start several
  independent processes together; each must acquire the lock in turn, claim a
  bounded set, and record ownership before releasing the lock.
- Run the probe first on the development filesystem, then as a small SDSC
  multi-process/multi-job smoke test on the shared path selected for the run.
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
- Configure the production root under the user's confirmed shared storage
  allocation; accept a different explicit root for development and tests.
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
- Two complete prediction runners racing over one shared backlog finish all
  synthetic work without duplicate predictions, with both job shard audits and
  the final run audit clean.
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

For the model-conversion increment, cover
`test_esmfold_output_expands_all_valid_atom37_coordinates_and_confidence`,
`test_full_atom_structure_record_derives_ca_and_backbone_views`, and
`test_structure_record_backbone_view_reports_missing_atoms`.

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

- Which exact shared writable path is backed by the user's reported 3 TB
  allocation, and what quota applies? The probe ran successfully on NFS, and
  the two-GPU pilot wrote prediction shards on NFS. The production run root
  still needs to be pointed at the confirmed 3 TB path.
- What is the structure-size distribution and what file-count/quota limits
  apply for approximately 3.8 million sequences? Run
  ``scripts/profile_sequence_input.py`` on the stable dataset to collect its
  length distribution; the dataset-specific report and SDSC quota values are
  still outstanding. No production input file is present in this checkout.
- Revisit one-shard-per-job only if observed chunk/file counts or recovery cost
  on Expanse show a need for fixed-size subshards.
- Current retry/health defaults are two attempts per sequence and eight
  failures within 300 seconds; tune after representative GPU runs.
- The pinned FP32 prediction runner and the 1,000-sequence pilot passed on
  Expanse V100 GPUs. Validate the four-GPU throughput estimate during the
  first production job and adjust subsequent sample sizes from its report.

## Remaining Expanse evidence to collect

The local implementation and tests are complete enough for these deployment
checks. Keep each probe root separate from production data. Record command
output and the Slurm job IDs in this plan after the SDSC run.

1. **Profile the stable production input.** The synthetic fixture at
   ``data/test-fixtures/sequences.parquet`` was profiled successfully on
   Expanse job ``56797882`` from the home/NFS checkout. It contains 4 sequences
   and 1,239 residues, with lengths 18–601; 2 sequences are over the 512-token
   batch budget and are not truncated. This verifies the wrapper and Parquet
   path on NFS, not the production input. Profile the production input once it
   is located:

   .. code-block:: console

      INPUT_PATH="$HOME/repos/scramblomics/data/test-fixtures/sequences.parquet" sbatch scripts/expanse_sequence_profile.sbatch

   The CPU-only wrapper uses Expanse's ``debug`` partition with a 30-minute
   limit and writes JSON to ``sequence-profile-<job-id>.out`` in the submit
   directory. The reported run identified the input filesystem as ``nfs``.
   Save the fields ``sequence_count``, ``total_residues``, min/max/mean,
   p50/p90/p95/p99 lengths, and ``sequences_longer_than_batch_budget``. The
   long sequences are not truncated. Record the configured run-root path and
   available quota if SDSC provides it. The Lustre quota wrapper is relevant
   only if a Lustre path is selected; skip it while using home/NFS. No NFS
   quota probe is currently provided.

2. **Check Zarr publication and selective reads on the shared filesystem.**
   Choose a new writable probe root, then submit write and read jobs with the
   same settings and shard path:

   .. code-block:: console

      ZARR_PROBE_ROOT="$HOME/phase10-zarr-probe"
      ZARR_PROBE_ROOT="$ZARR_PROBE_ROOT" sbatch scripts/expanse_zarr_storage_probe.sbatch
      ZARR_PROBE_ROOT="$ZARR_PROBE_ROOT" PROBE_MODE=read sbatch scripts/expanse_zarr_storage_probe.sbatch

   The write job must finish before submitting the read job. Keep both output
   files. Confirm the read reports ``coordinate_dtype: float32`` and checks
   rows 0, 500, and 999 (the default 1,000-record probe). Record path class,
   job IDs, file count, bytes, and write/read elapsed seconds. Use identical
   ``PROBE_RECORDS``, ``PROBE_RESIDUES``, and ``PROBE_BATCH_SIZE`` values if
   overriding defaults. The wrapper uses CPU ``debug`` and records the path's
   filesystem type. The reported profile job confirmed home is mounted as NFS
   on the compute node. This small test checks NFS visibility and Zarr
   behavior, but does not establish that home is suitable for production-scale
   structure storage.

3. **Prediction checks on Expanse — passed.** Job ``56801285`` ran the
   two-sequence smoke on a V100 with the pinned environment, completed both
   predictions, and passed the independent audit. Job ``56803171`` ran the
   1,000-sequence Aβ42 triplet pilot on two V100 GPUs; all 1,000 completed in
   92.97 seconds with no failed attempts and a clean shard audit. The pilot
   input is ``data/test-fixtures/ab42-triplet-pilot.parquet``. Four-GPU
   production throughput is estimated from this two-GPU rate with linear
   scaling and a 25% safety margin; it has not yet been measured directly.

4. **Recheck concurrent checkout evidence if the earlier output is no longer
   available.** The user reported two overlapping SDSC probe jobs with unique
   claims and all IDs checked in. If repeating it, use one shared writable
  ``CLAIM_PROBE_ROOT`` on the target shared path, submit the helper twice
  without ``--reset``, and retain both ``.out`` files and JSON reports. For
  the current home/NFS check, use ``$HOME/phase10-claim-probe`` and omit the
  Lustre constraint.
  The two reports should show disjoint claims and the completed ledger should
   have zero pending/claimed IDs. Capture start and end timestamps if scheduler
   overlap is being claimed.

### Acceptance evidence record

| Check | Evidence to record | Status |
| --- | --- | --- |
| Local implementation | Pinned suite: 136 passed, 1 skipped; real ESMFold integration: 2 passed; docs, compilation, wrapper syntax, and diff checks pass | Verified locally |
| Sequence profile and quota | JSON report, shared path, applicable quota evidence | Fixture profile passed on NFS; production input and NFS quota remain unknown |
| Shared Zarr write/read | Jobs 56798986 (write) and 56799092 (read), NFS path `/home/aguerrero/phase10-zarr-probe`; 1,000 × 200-residue records, 130 files, 19,601,003 bytes; write 1.947 s, read 0.396 s; selective rows 0/500/999 and float32 confirmed | Passed on home/NFS |
| V100 prediction smoke and two-GPU pilot | Job 56801285 passed the V100 smoke audit; job 56803171 completed 1,000 42-residue permutations in 92.97 seconds on two V100 GPUs with a clean shard audit | Passed on Expanse; four-GPU rate remains estimated |
| Shared claim probe | Jobs 56799832 and 56800032 overlapped on host `exp-7-59` using the same NFS root; both report pass and a final ledger with 400 successes, 0 pending, and 0 claimed | NFS overlap/final state observed; per-job JSON reports needed to verify disjoint claims on a fresh ledger |

## Progress

- Implemented the first standalone filesystem checkout probe in
  `scripts/probe_filesystem_claims.py` and its small synthetic ledger helper.
- Added `scripts/expanse_filesystem_claim_probe.sbatch` for two-job testing on
  Expanse CPU `debug`, plus a guide covering the shared root and submission.
- A local four-process probe and a manual two-invocation concurrent probe
  passed on the development filesystem. The user reports two overlapping
  SDSC debug jobs passed with disjoint claims and all IDs checked in;
  the exact probe-root filesystem class was not recorded, so the behavior is
  user-reported but the target filesystem class is not yet verified.
- Added GPU-free integration tests and the probe guide. Local CLI smoke runs
  and checkout integration tests pass.
- Inspected the Transformers 4.48.3 model source: positions are stacked with
  structure-module iteration first; output includes atom14 positions,
  atom37-to-atom14 mapping, atom37 existence mask, per-atom pLDDT, and pTM.
- Updated the ESMFold adapter to select the final iteration and retain all
  valid atom37 heavy atoms in `StructureRecord`; packed atom names and residue
  identities make removed padding explicit. Focused ESMFold/model tests pass
  in the local `protein_scramble` environment, though that environment's
  Transformers/Torch versions differ from the Expanse pins.
- Added optional Hugging Face revision tracking to `ESMFoldSettings` and
  derived CA/backbone coordinate accessors to `StructureRecord`. Updated the
  design and prediction/schema documentation to make full-atom coordinates the
  canonical representation.
- Full local suite: 100 passed, 1 optional real-ESMFold test skipped. Strict
  Sphinx build succeeded; Sphinx emitted dependency deprecation warnings.
- Added appendable job-owned Zarr shards with packed full-atom coordinates,
  variable-length offsets, selective row reads, and recovery of coordinate or
  metadata tails that were written before a committed index row. Batch appends
  commit metadata with one fsync per prediction batch rather than one fsync per
  structure. Unit tests cover full-atom round trips and interrupted batch-tail
  recovery.
- Added the fixed-width shared prediction ledger with input fingerprinting,
  atomic bounded claims, retry events, deadlines, clean claim release, and
  expired-job claim reclamation. The ledger tests include concurrent claimers
  and prove no duplicate successful claims locally.
- Added ``PredictionWorker.predict_with_structures`` and the matching pool
  method so the job coordinator receives the structures after prediction.
- Added the single-node job runner, Expanse Slurm wrapper, machine-readable job
  report, and independent ledger-to-shard audit. A mocked end-to-end test
  covers claim, prediction, shard commit, ledger completion, and audit. Each
  job also runs a scoped audit of its own shard during shutdown and includes
  that result in its report.
- Added optional audit repair for the crash window between shard append and
  ledger check-in. It adopts a uniquely matching structure only after its
  producing job is finished or deadline-expired; duplicate IDs remain audit
  errors. Repair refuses to overwrite a sequence claim held by another live
  job.
- The GPU pool now detects child-process exit instead of waiting indefinitely
  and accepts a prediction timeout. The runner spends only the pre-reserve
  prediction budget on a claimed batch, terminates workers if that budget is
  exhausted, releases unfinished claims, and writes a report on both normal
  and exception exits.
- Shard rows and successful ledger check-ins now commit in batches, reducing
  synchronous metadata fsyncs from one per structure to one per prediction
  batch. Claims default to 128 sequence IDs per transaction to avoid hundreds
  of thousands of lock/fsync cycles over the full input; the value is
  configurable. A 50,000-sequence synthetic audit test checks stored successes
  and compressed unfinished ranges.
- Added shard compaction with a durable input-index-to-row mapping and a
  two-phase ledger publication. Old source shards remain active until the
  compacted shard is fully written and ledger locations are switched; a
  publication interrupted after its prepare state can be resumed. Prediction
  jobs cannot register while compaction is active. Tests cover 1,000 rows and
  an injected interruption between ledger state repointing and catalog finish.
- Job-scoped audits read at most 256 full structures at once, obey the job's
  remaining shutdown reserve, and inspect only that job's shard. The separate
  all-shard audit also reads coordinate rows in bounded batches.
- Added explicit stale-lock recovery tied to a confirmed Slurm job ID and a
  recovery marker that blocks concurrent ledger operations during removal.
- Added scheduler reconciliation at job startup. Existing claims are requeued
  immediately only when ``sacct`` reports a terminal job state; unavailable or
  delayed scheduler data leaves claims protected until deadline plus grace.
- Added a GPU-free, two-job Zarr storage probe with a CPU ``debug`` partition
  wrapper. The local write/read smoke test
  passed; on Expanse, run the write mode and then read mode from separate jobs
  on the same shared shard path and record file count, bytes, and visibility.
  The synthetic default is 1,000 structures of 200 alanine residues with five
  heavy atoms each; both write and read modes report record count, file count,
  bytes, and elapsed time. Local default-scale write/reopen/selective-read
  passed: 1,000 records, 130 files, 19,601,003 bytes; write took 2.71 seconds
  and read verification took 0.75 seconds on the development filesystem.
- Aligned the Expanse prediction and Zarr probe wrappers with the repository's
  ``scramblomics`` environment and existing module setup (``gpu`` and
  ``slurm``). Both now print host/job/environment details; the prediction
  wrapper also prints GPU visibility and the active Torch, Transformers, and
  Zarr versions so a failed cluster run is diagnosable from its Slurm output.
- Removed temporary device and traceback debug prints from ESMFold prediction;
  sequence-level error type and message remain available in the job report.
- Cleaned the existing standalone GPU validation script's temporary device
  debug output and fixed its failure handler to import ``traceback`` before
  printing an inference failure.
- Changed Parquet sequence input to indexed Arrow-batch reads with a bounded
  cache. Large single-row-group files no longer force the runner to load the
  entire input table into Python memory; added coverage for stable random
  access and the cache bound.
- Capped shutdown audit time so it preserves a report/cleanup margin before
  the Slurm deadline; the margin is at least five seconds and scales to 20%
  of the configured reserve up to one minute. Startup reconciliation preserves
  the configured prediction reserve. Focused tests cover both budgets.
- Persisted a pending-audit marker when a runner finishes or a scheduler
  confirms that a shard owner has ended. New jobs reconcile those terminal
  shards before registration, and already-running jobs pause new claims while
  reconciliation is pending. Unresolved mismatches block new claims. Tests
  cover the append/check-in interruption window and both gates.
- Added a streaming sequence-input profiler for count, total residues, and
  length percentiles; it reports how many sequences exceed the token batching
  budget and explicitly indicates that these sequences are not truncated.
- Built an isolated environment directly from ``environment.yml`` with
  PyTorch 2.5.1+cu121 and Transformers 4.48.3. Both real ESMFold integration
  tests pass on the local A6000. The actual pinned FP32 prediction entry point
  predicted two tiny FASTA records, committed them to Zarr, and passed its
  ledger-to-shard audit; stored structures had 70 and 71 atoms with nine
  derived CA coordinates each. An actual FP16 runner attempt failed inside
  Transformers' pTM ``compute_tm`` with an empty argmax; production defaults
  now use FP32, consistent with the repository's V100 validation wrapper.
  The entry point and Slurm wrapper now also default to one recycle and chunk
  size 64, matching V100 validation. FP16/BF16 settings are rejected explicitly
  on the pinned runtime.
- The failed FP16 smoke report exposed that the CLI returned success despite
  terminal ledger failures. It now exits nonzero after writing the report when
  terminal failures remain or the shard audit is not clean; ordinary deadline
  stops with resumable pending work stay successful.
- Added ``scripts/retry_failed_predictions.py`` to requeue terminal sequence
  failures intentionally before a later job. The ledger refuses this operation
  during compaction or while any terminal shard reconciliation is pending.
- Exercised the retry command end to end on the pinned GPU: requeued two
  terminal failures from the observed FP16 failure, reran them with FP32 in a
  second job, and confirmed an all-shard audit reports two successes with no
  missing, orphan, or duplicate rows.
- Added ``scripts/expanse_esmfold_prediction_smoke.sbatch`` so the target GPU
  check can generate its own two-sequence input, run the production predictor
  with V100 validation settings, and independently audit a job-specific test
  run root.
- Added a barrier-synchronized two-runner race test against one shared
  20-sequence backlog. Both jobs completed disjoint claims, and ledger counts,
  both per-job shard audits, and the final run audit were clean.
- Ran the Zarr probe script in the pinned environment on a local 50-structure,
  32-residue shard. Write and reopen/read both passed; the read verified
  float32 coordinates and selected rows 0, 25, and 49. This checks the probe
  implementation locally, not Expanse filesystem behavior.
- All seven Expanse wrapper scripts pass ``bash -n`` on the current checkout.
- Updated the filesystem-probe guide to distinguish its intentionally simple
  stale-lock behavior from the implemented production ledger recovery policy,
  and linked operators to the production recovery instructions.
- Added CPU-only Expanse profile, quota, Zarr, and filesystem-claim wrappers
  for the ``debug`` partition. The profile gets 30 minutes; the Zarr test gets
  ten minutes; the claim probe gets eight minutes; quota gets five minutes.
- Removed Lustre as a hard-coded path requirement from the profile, prediction,
  smoke, Zarr, claim-probe, and validation wrappers. They log the filesystem
  type of selected input/output paths. Users add ``--constraint=lustre`` when
  the chosen path is on Lustre. The quota wrapper remains Lustre-specific.
- Added a CPU-only Lustre quota wrapper that records user and optional group
  byte/inode limits to a Slurm output file, with the same path-class preflight.
- Added the quota-wrapper command to the storage runbook and records its
  ``lustre-quota-<job-id>.out`` artifact in the acceptance evidence checklist.
- Replaced the remaining ``/data`` and generic ``/shared/project`` runbook
  examples with the Expanse project Lustre path pattern and the wrapper's
  configured account, ``utk154``. The examples add ``--constraint=lustre``
  only for Lustre paths; other wrappers log the selected path's filesystem
  type. Confirm directory access and quota before using the examples.
- Full pinned-environment suite passes (136 passed, 1 optional
  real ESMFold test skipped by default), and explicitly enabled real tests both
  pass. Strict Sphinx HTML build, Python compilation, Slurm shell syntax, and
  ``git diff --check`` also pass.
- Added ``tests/__init__.py`` after the clean full-suite invocation exposed
  that an unrelated installed ``tests`` package shadowed this checkout's
  fixture imports; this makes test collection stable in the pinned environment.
- Environment evidence: the pre-existing ``protein_scramble`` environment has
  PyTorch 2.8.0 with CUDA unavailable and Transformers 5.8.0. An isolated
  environment from ``environment.yml`` has the exact pinned versions and CUDA
  enabled on both local A6000s. This host still has no ``sbatch`` or
  ``squeue`` commands, so Expanse V100 behavior and target scheduler/filesystem
  semantics remain unverified.
- Added the four-GPU, 48-hour Expanse production wrapper with a 15-minute
  shutdown reserve and repeat-safe use of the same input/run root. The
  two-GPU pilot projects approximately 2.77 million predictions per 48-hour
  job after a 25% safety margin; four-GPU throughput remains an estimate.
- Remaining Phase 10 work: verify cross-job claim disjointness from the NFS
  probe reports or a fresh-root run, confirm the actual path backed by the
  reported 3 TB allocation, generate and run a production-sized sample, and
  compare actual output rate with the estimate. These deployment checks remain
  acceptance gaps, so Phase 10 is not complete.
