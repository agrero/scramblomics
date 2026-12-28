#!/bin/bash
#SBATCH --job-name=filesystem-claim-probe
#SBATCH --partition=gpu-debug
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

PROJECT_DIR="${PROJECT_DIR:-$PWD}"
CLAIM_PROBE_ROOT="${CLAIM_PROBE_ROOT:?Set CLAIM_PROBE_ROOT to the shared test directory before sbatch}"
cd "$PROJECT_DIR"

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
