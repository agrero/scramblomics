Filesystem checkout probe
=========================

Before implementing prediction persistence or a production job runner, test
whether a shared filesystem supports the atomic operations needed to check out
sequence batches safely. The probe uses only Python's standard library and
synthetic sequence IDs; it does not load ESMFold, require a GPU, or touch the
production sequence collection.

Local smoke test
----------------

Run a fresh probe using a temporary directory::

   python scripts/probe_filesystem_claims.py --root /tmp/scramblomics-claims \
       --reset --sequences 100 --workers 4 --batch-size 5

The workers compete for batches under one ledger. They hold the lock only
while selecting and recording claims, then simulate prediction outside the
lock and check their IDs in. The report shows claimed IDs by worker and a
summary. A successful local run should have zero duplicate claims, no local
claims left unchecked, and all IDs successful when no other job is running.

Shared-filesystem check
-----------------------

Use a new persistent shared directory on Expanse. Lustre is not required for
the probe; SDSC's project Lustre layout is
``/expanse/lustre/projects/<slurm-account>/<user>``; the examples use
``utk154`` for the account in the Slurm wrapper. Start two Slurm jobs with the
same ``--root`` at roughly the same time, each with a
different ``--run-id`` and without ``--reset``. Each invocation also starts
multiple local worker processes. For example, submit two copies of::

   python scripts/probe_filesystem_claims.py --root \
       "/expanse/lustre/projects/utk154/$USER/claim-probe-01" \
       --sequences 200 --workers 4 --batch-size 5 --run-id job-A

   python scripts/probe_filesystem_claims.py --root \
       "/expanse/lustre/projects/utk154/$USER/claim-probe-01" \
       --sequences 200 --workers 4 --batch-size 5 --run-id job-B

The explicit root must be shared and persistent across both jobs. Do not use
``--reset`` while another invocation is using that root. After both jobs exit,
inspect both JSON reports and the ledger. The combined worker claim lists must
have no duplicate IDs, and the ledger should show all synthetic IDs successful
with no pending or claimed rows. The reports and ledger are small enough to
inspect directly for this probe.

A local pass only tests the development filesystem. Record the SDSC path,
Slurm job IDs, command options, report summaries, and outcome separately. If
jobs produce duplicate claims, unreadable/intermittent ledger updates, or
lock timeouts, do not build dependent prediction/storage workflows on this
protocol; select and test a coordination primitive supported by SDSC.

CPU debug Slurm helper
----------------------

``scripts/expanse_filesystem_claim_probe.sbatch`` requests one CPU node in
``debug`` for eight minutes. It does not request a GPU. After pulling the
repository and activating the configured
``scramblomics`` environment, run from the checkout or set ``PROJECT_DIR`` to
its path. By default, both jobs write under
``$PROJECT_DIR/.claim-probe-test``. You can override that with
``CLAIM_PROBE_ROOT`` if another shared writable location is preferred. Submit
the helper twice, using the same root and no reset::

   export PROJECT_DIR=/path/to/scramblomics
   CLAIM_PROBE_ROOT="/expanse/lustre/projects/utk154/$USER/phase10-claim-probe" sbatch --constraint=lustre scripts/expanse_filesystem_claim_probe.sbatch
   CLAIM_PROBE_ROOT="/expanse/lustre/projects/utk154/$USER/phase10-claim-probe" sbatch --constraint=lustre scripts/expanse_filesystem_claim_probe.sbatch

The two jobs get distinct Slurm IDs and report files. If the scheduler starts
them at different times, they may not overlap; check their start/end times in
the Slurm output before treating the run as a simultaneous-job test. Each job
also starts four local competing processes. Standard output and error files
are written in the directory from which ``sbatch`` is called. The probe ledger
and JSON reports are written under ``$PROJECT_DIR/.claim-probe-test`` or the
overridden ``CLAIM_PROBE_ROOT``. The Slurm ``.out`` file includes explicit UTC
start and end timestamps for checking whether the jobs overlapped.

The probe accepts the shared filesystem you select and prints its type and
path in the output. If the selected root is on Lustre, add
``--constraint=lustre`` to both ``sbatch`` commands so Slurm chooses a node
with that mount. For a small coordination check, the checkout and probe root
may stay in home; that does not validate large-scale prediction storage.

The implementation is intentionally a probe, not the production ledger. It
uses atomic exclusive file creation for the short lock and atomic replacement
for the small JSON ledger. It has no stale-lock recovery; if a probe process is
forcibly killed while holding the lock, inspect and remove the lock only after
confirming no process still owns the probe. The production prediction ledger
uses its own recovery policy: it reclaims sequence claims immediately when
Slurm accounting confirms the owner job has ended, otherwise it waits until
the recorded deadline plus grace period. Recovery of a stranded short-lived
ledger lock is a separate operator command; see :doc:`storage`.
