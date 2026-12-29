#!/bin/bash
#SBATCH --job-name=esmfold-predict
#SBATCH --partition=gpu-debug
#SBATCH --constraint="lustre"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --account=utk154
#SBATCH --time=00:30:00
#SBATCH --output=esmfold-%j.out
#SBATCH --error=esmfold-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
INPUT_PATH="${INPUT_PATH:?Set INPUT_PATH to the stable FASTA/TSV/Parquet sequence input}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to the shared run directory with enough capacity}"
ENV_NAME="${ENV_NAME:-scramblomics}"
TIME_RESERVE_SECONDS="${TIME_RESERVE_SECONDS:-300}"
CLAIM_BATCH_SIZE="${CLAIM_BATCH_SIZE:-128}"
MAX_TOKENS="${MAX_TOKENS:-512}"
NUM_RECYCLES="${NUM_RECYCLES:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-64}"

cd "$PROJECT_DIR"
mkdir -p "$RUN_ROOT"
require_lustre_path() {
  local path="$1" label="$2" fs_type
  fs_type="$(stat -f -c '%T' -- "$path")"
  if [[ "$fs_type" != "lustre" ]]; then
    echo "$label must be on Lustre (found $fs_type): $path" >&2
    exit 2
  fi
  echo "$label filesystem: $fs_type ($path)"
}

require_lustre_path "$INPUT_PATH" "Input"
require_lustre_path "$RUN_ROOT" "Run root"
export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
source /etc/profile.d/modules.sh
module purge
module load gpu
module load slurm
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME"

echo "Host: $(hostname)"
echo "Slurm job: $SLURM_JOB_ID"
echo "Environment: $ENV_NAME"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c 'import torch, transformers, zarr; print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} transformers={transformers.__version__} zarr={zarr.__version__}")'

python scripts/predict_esmfold.py \
  --input "$INPUT_PATH" \
  --run-root "$RUN_ROOT" \
  --job-id "$SLURM_JOB_ID" \
  --time-reserve-seconds "$TIME_RESERVE_SECONDS" \
  --claim-batch-size "$CLAIM_BATCH_SIZE" \
  --max-tokens "$MAX_TOKENS" \
  --num-recycles "$NUM_RECYCLES" \
  --chunk-size "$CHUNK_SIZE" \
  --precision float32
