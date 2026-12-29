Storage, analysis, and export
==============================

Zarr storage
------------

:class:`protein_scramble.storage.ZarrStructureStore` is the canonical lossless
coordinate store. Coordinates are kept as float32 in one chunked array and
variable-length structures are located with an offsets array. Reading selected
IDs slices only those coordinate ranges. A JSON index carries identifiers and
atom/residue metadata without duplicating coordinates.

:class:`protein_scramble.storage.ZarrStructureShard` is the appendable,
single-job variant intended for prediction output. It stores many full-atom
structures in chunked coordinates, structure offsets, one JSONL metadata index,
and a compact index of metadata byte offsets. The writer appends coordinate
data before publishing a batch of metadata rows with one index fsync; reopening
keeps complete committed rows and trims an uncommitted tail left by
interruption. Each job must own its shard. The shared prediction
ledger records a shard and row so later reads can use ``read_rows`` without
scanning other shards or loading unrelated coordinate data. Shards are compacted
separately from prediction. Prediction batches check their successful rows into
the fixed-width ledger together, with one state fsync per batch.

HPC job shards and audit
------------------------

``scripts/predict_esmfold.py`` writes a job-owned shard under
``<run-root>/structures`` and records its location in the prediction ledger.
The job report is written under ``<run-root>/reports``. Run
``scripts/audit_prediction_run.py`` with the same input file and run root to
check successful ledger locations against the stored sequence IDs. Orphan
rows are reported for operator review. Add ``--repair`` to adopt a uniquely
matching row from a finished or deadline-expired job, which repairs the crash
window after a shard append and before ledger check-in. It never adopts output
from a job still recorded as running or deletes a shard row.
Each job also audits its own shard at shutdown and includes that result in its
report, avoiding a full scan of every prior job shard at every run.

After prediction jobs have finished, run
``scripts/compact_prediction_shards.py --input ... --run-root ...`` to merge
active job shards into one shard. It persists an input-index-to-row mapping,
then repoints the ledger; old shard directories remain on disk as inactive
sources until an operator removes them after checking the compacted shard and
audit report. If compaction stops after ledger publication begins, rerunning
the command completes the recorded transaction. A staging interruption before
publication must first be confirmed inactive and abandoned with
``scripts/compact_prediction_shards.py --discard-staging``.

Each shard has one writer. Do not point two processes at the same job shard.
The ledger's short-lived exclusive-create lock is expected to be released in a
``finally`` block. A hard node/process loss during a ledger operation can leave
``ledger/coordination.lock`` behind; after verifying no process is editing the
ledger, an operator can run ``scripts/recover_prediction_lock.py`` with
``--confirm-job-ended <job-id>``. The supplied ID must match the lock owner.
Expired sequence claims are separately reclaimed by ledger deadline policy.
At the start of a job, the runner also asks ``squeue``/``sacct`` about prior
Slurm owners and immediately requeues claims only when accounting returns a
terminal state. Missing scheduler commands or not-yet-visible accounting are
treated as unknown, so those claims remain protected until their recorded
deadline plus grace period.
If a hard stop also leaves ``ledger/coordination.recovery.lock``, remove that
marker only after verifying that no lock-recovery command is still running.

Shared-filesystem storage probe
-------------------------------

``scripts/probe_zarr_storage.py`` verifies batch append, close/reopen,
selective row reads, float32 coordinates, file count, byte count, and elapsed
time without loading ESMFold. For a shared-filesystem check, submit a write
job with a new shared probe directory, then submit a read job against that
same directory::

    ZARR_PROBE_ROOT="/expanse/lustre/projects/utk154/$USER/phase10-zarr-probe"
    ZARR_PROBE_ROOT="$ZARR_PROBE_ROOT" sbatch scripts/expanse_zarr_storage_probe.sbatch
    ZARR_PROBE_ROOT="$ZARR_PROBE_ROOT" PROBE_MODE=read sbatch scripts/expanse_zarr_storage_probe.sbatch

The example path uses Expanse's project Lustre layout
``/expanse/lustre/projects/${SLURM_JOB_ACCOUNT}/${USER}`` and the wrappers'
current ``utk154`` account. Confirm write access and any project-specific
subdirectory before submitting. SDSC documents this project path layout in its
`Lustre guide <https://hpc-training.sdsc.edu/hpc-training-docs/sdsc-summer-institute-2023/3.2_data_management/tutorials/LUSTRE/>`_.

The Expanse wrapper runs in the CPU ``shared`` partition without requesting a
GPU. It requests ``--constraint="lustre"`` so Slurm schedules the job on a
node with the Lustre mount, then verifies the probe root is on Lustre.
The output records the detected filesystem type and root. Run the quota check
with the CPU-only Slurm wrapper; it saves user and optional group quota output
in ``lustre-quota-<job-id>.out``::

    QUOTA_PATH="$ZARR_PROBE_ROOT" sbatch scripts/expanse_storage_quota_probe.sbatch
    QUOTA_PATH="$ZARR_PROBE_ROOT" PROJECT_GROUP="$PROJECT_GROUP" sbatch scripts/expanse_storage_quota_probe.sbatch

Set ``PROJECT_GROUP`` to the group that owns the allocation; omit the second
submission if no group quota applies. The wrapper checks that the requested
path is on Lustre before querying limits.
SDSC's `Expanse filesystem guidance
<https://access-ci.atlassian.net/wiki/spaces/ACCESSdocumentation/pages/467111296/Expanse+-+SDSC>`_
also documents a 2-million-file-per-user limit on Lustre scratch, which makes
the Zarr file-count result material to the production layout.

Each job reports record count, residues per structure, file count, total bytes,
and elapsed time. The write job defaults to 1,000 synthetic structures with
200 alanine residues and five heavy atoms per residue. The second job checks
rows at the beginning, middle, and end, so it tests that committed Zarr
metadata and chunks are visible after the writer exits. Set ``PROBE_RESIDUES``
or ``PROBE_RECORDS`` on both submissions to match the scale you want to
measure; use the same values for write and read jobs.

Parquet metadata
----------------

Tabular metadata and analysis results use Parquet when a local engine such as
pyarrow is installed. The coordinate store remains Zarr; PDB and mmCIF are
interchange formats only.

Analysis and viewers
--------------------

:func:`protein_scramble.structure_analysis.pairwise_distances` and
:func:`protein_scramble.structure_analysis.rmsd_matrix` operate directly on
arrays. Selected structures can be rendered on demand with
:func:`protein_scramble.structure_export.write_pdb` or ordered trajectory frames
with :func:`protein_scramble.structure_export.write_multimodel_pdb`. The output
is suitable for inspection in ChimeraX or VMD and is never the canonical store.
