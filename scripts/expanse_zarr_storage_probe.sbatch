#!/bin/bash
#SBATCH --job-name=zarr-storage-probe
#SBATCH --partition=shared
#SBATCH --constraint="lustre"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --account=utk154
#SBATCH --time=00:10:00
#SBATCH --output=zarr-storage-probe-%j.out
#SBATCH --error=zarr-storage-probe-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
ZARR_PROBE_ROOT="${ZARR_PROBE_ROOT:?Set ZARR_PROBE_ROOT to a shared writable test directory}"
PROBE_MODE="${PROBE_MODE:-write}"
PROBE_RECORDS="${PROBE_RECORDS:-1000}"
PROBE_BATCH_SIZE="${PROBE_BATCH_SIZE:-64}"
PROBE_RESIDUES="${PROBE_RESIDUES:-200}"
ENV_NAME="${ENV_NAME:-scramblomics}"

cd "$PROJECT_DIR"
mkdir -p "$ZARR_PROBE_ROOT"
fs_type="$(stat -f -c '%T' -- "$ZARR_PROBE_ROOT")"
if [[ "$fs_type" != "lustre" ]]; then
  echo "Zarr probe root must be on Lustre (found $fs_type): $ZARR_PROBE_ROOT" >&2
  exit 2
fi
echo "Zarr probe filesystem: $fs_type ($ZARR_PROBE_ROOT)"

export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
source /etc/profile.d/modules.sh
module purge
module load cpu
module load slurm
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME"

echo "Host: $(hostname)"
echo "Slurm job: $SLURM_JOB_ID"
echo "Environment: $ENV_NAME"
python -c 'import zarr; print(f"zarr={zarr.__version__}")'

python scripts/probe_zarr_storage.py \
  --mode "$PROBE_MODE" \
  --shard "$ZARR_PROBE_ROOT/zarr-probe.zarr" \
  --records "$PROBE_RECORDS" \
  --batch-size "$PROBE_BATCH_SIZE" \
  --residues "$PROBE_RESIDUES"
