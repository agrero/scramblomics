#!/bin/bash
#SBATCH --job-name=esmfold-v100-validation
#SBATCH --partition=gpu-debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=200G
#SBATCH --time=00:08:00
#SBATCH --account=utk154
#SBATCH --output=outs/esmfold-validation-%j.out
#SBATCH --error=errors/esmfold-validation-%j.err
#SBATCH --mail-user=aguerre4@vols.utk.edu
#SBATCH --mail-type=BEGIN,END

set -euo pipefail

# Expanse exposes the GPU software/module path through `gpu`. The site guide
# recommends resetting inherited modules and loading `slurm` in batch jobs.
# Do not hard-code a CUDA version here; inspect `module spider cuda` if the
# installed PyTorch build needs a matching site CUDA runtime.
source /etc/profile.d/modules.sh
module purge
module load gpu
module load slurm

eval "$(micromamba shell hook --shell bash)"
micromamba activate scramblomics 

# Adjust these two paths for the account and environment on Expanse.
PROJECT_DIR="${PROJECT_DIR:-$PWD}"
MODEL_CACHE="${MODEL_CACHE:-$HOME/.cache/huggingface}"

cd "$PROJECT_DIR"
mkdir -p "$MODEL_CACHE"

echo "Host: $(hostname)"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

python -u scripts/validate_esmfold.py \
    --devices cuda:0 \
    --max-tokens 512 \
    --lengths 64 \
    --num-recycles 1 \
    --chunk-size 64 \
    --precision float32 \
    --cache-dir "$MODEL_CACHE" \
    --output "esmfold-debugn-${SLURM_JOB_ID}.json"
