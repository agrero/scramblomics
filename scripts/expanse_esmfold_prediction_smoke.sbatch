#!/bin/bash
#SBATCH --job-name=esmfold-runner-smoke
#SBATCH --partition=gpu-debug
#SBATCH --constraint="lustre"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --account=utk154
#SBATCH --time=00:30:00
#SBATCH --output=esmfold-runner-smoke-%j.out
#SBATCH --error=esmfold-runner-smoke-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
BASE_RUN_ROOT="${BASE_RUN_ROOT:?Set BASE_RUN_ROOT to a shared writable test directory}"
RUN_ROOT="$BASE_RUN_ROOT/esmfold-smoke-$SLURM_JOB_ID"
ENV_NAME="${ENV_NAME:-scramblomics}"
MODEL_CACHE="${MODEL_CACHE:-$HOME/.cache/huggingface}"
INPUT_PATH="$RUN_ROOT/inputs/smoke.fasta"

cd "$PROJECT_DIR"
mkdir -p "$BASE_RUN_ROOT" "$MODEL_CACHE"
require_lustre_path() {
  local path="$1" label="$2" fs_type
  fs_type="$(stat -f -c '%T' -- "$path")"
  if [[ "$fs_type" != "lustre" ]]; then
    echo "$label must be on Lustre (found $fs_type): $path" >&2
    exit 2
  fi
  echo "$label filesystem: $fs_type ($path)"
}

require_lustre_path "$BASE_RUN_ROOT" "Smoke run root"
mkdir -p "$(dirname "$INPUT_PATH")"
cat > "$INPUT_PATH" <<'FASTA'
>phase10-smoke-a
ACDEFGHIK
>phase10-smoke-b
LMNPQRSTV
FASTA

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
echo "Run root: $RUN_ROOT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c 'import torch, transformers, zarr; print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} transformers={transformers.__version__} zarr={zarr.__version__}")'

python scripts/predict_esmfold.py \
  --input "$INPUT_PATH" \
  --run-root "$RUN_ROOT" \
  --job-id "$SLURM_JOB_ID" \
  --deadline-epoch "$SLURM_JOB_END_TIME" \
  --time-reserve-seconds 300 \
  --devices cuda:0 \
  --max-tokens 512 \
  --claim-batch-size 2 \
  --num-recycles 1 \
  --chunk-size 64 \
  --precision float32 \
  --cache-dir "$MODEL_CACHE"

python scripts/audit_prediction_run.py \
  --input "$INPUT_PATH" \
  --run-root "$RUN_ROOT"
