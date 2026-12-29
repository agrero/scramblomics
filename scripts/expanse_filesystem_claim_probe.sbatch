#!/bin/bash
#SBATCH --job-name=filesystem-claim-probe
#SBATCH --partition=gpu-debug
#SBATCH --constraint="lustre"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=00:08:00
#SBATCH --account=utk154
#SBATCH --export=ALL
#SBATCH --output=filesystem-claim-probe-%j.out
#SBATCH --error=filesystem-claim-probe-%j.err

set -euo pipefail

source /etc/profile.d/modules.sh
module purge
module load gpu
module load slurm

eval "$(micromamba shell hook --shell bash)"
micromamba activate scramblomics

PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
CLAIM_PROBE_ROOT="${CLAIM_PROBE_ROOT:-$PROJECT_DIR/.claim-probe-test}"
cd "$PROJECT_DIR"
mkdir -p "$CLAIM_PROBE_ROOT"
fs_type="$(stat -f -c '%T' -- "$CLAIM_PROBE_ROOT")"
if [[ "$fs_type" != "lustre" ]]; then
    echo "Claim probe root must be on Lustre (found $fs_type): $CLAIM_PROBE_ROOT" >&2
    exit 2
fi
echo "Claim probe filesystem: $fs_type ($CLAIM_PROBE_ROOT)"

echo "Job start UTC: $(date -u '+%Y-%m-%dT%H:%M:%SZ')"
trap 'echo "Job end UTC: $(date -u "+%Y-%m-%dT%H:%M:%SZ")"' EXIT
echo "Host: $(hostname)"
echo "Slurm job: ${SLURM_JOB_ID:-unknown}"
echo "Probe root: $CLAIM_PROBE_ROOT"

python -u scripts/probe_filesystem_claims.py \
    --root "$CLAIM_PROBE_ROOT" \
    --sequences 400 \
    --workers 4 \
    --batch-size 5 \
    --prediction-delay 0.05 \
    --lock-timeout 60 \
    --run-id "job-${SLURM_JOB_ID:-local}"
