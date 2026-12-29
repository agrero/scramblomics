#!/bin/bash
#SBATCH --job-name=ab42-triplet-predict
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gpus=4
#SBATCH --account=utk154
#SBATCH --time=48:00:00
#SBATCH --export=ALL
#SBATCH --output=ab42-predict-%j.out
#SBATCH --error=ab42-predict-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
INPUT_PATH="${INPUT_PATH:?Set INPUT_PATH to a stable triplet-permutation Parquet file}"
RUN_ROOT="${RUN_ROOT:?Set RUN_ROOT to a persistent shared directory with sufficient capacity}"
ENV_NAME="${ENV_NAME:-scramblomics}"
TIME_RESERVE_SECONDS="${TIME_RESERVE_SECONDS:-900}"
CLAIM_BATCH_SIZE="${CLAIM_BATCH_SIZE:-128}"
MAX_TOKENS="${MAX_TOKENS:-512}"
NUM_RECYCLES="${NUM_RECYCLES:-1}"
CHUNK_SIZE="${CHUNK_SIZE:-64}"
PILOT_COMPLETED="${PILOT_COMPLETED:-1000}"
PILOT_ELAPSED_SECONDS="${PILOT_ELAPSED_SECONDS:-92.97199368476868}"
SAFETY_FACTOR="${SAFETY_FACTOR:-0.75}"
SEQUENCES_PER_SECOND_ESTIMATE="${SEQUENCES_PER_SECOND_ESTIMATE:-16.1338908692}"
WALLTIME_SECONDS=172800
PRODUCTION_GPUS=4
PILOT_GPUS=2

cd "$PROJECT_DIR"
if [[ ! -f "$INPUT_PATH" ]]; then
  echo "Input Parquet does not exist: $INPUT_PATH" >&2
  exit 2
fi
mkdir -p "$RUN_ROOT"

report_path_filesystem() {
  local path="$1" label="$2" fs_type
  fs_type="$(stat -f -c '%T' -- "$path")"
  echo "$label filesystem: $fs_type ($path)"
}

report_path_filesystem "$INPUT_PATH" "Input"
report_path_filesystem "$RUN_ROOT" "Run root"

source /etc/profile.d/modules.sh
module purge
module load gpu
module load slurm
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME"

export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
echo "Host: $(hostname)"
echo "Slurm job: $SLURM_JOB_ID"
echo "Slurm deadline: ${SLURM_JOB_END_TIME:-unavailable}"
echo "Environment: $ENV_NAME"
echo "Run root: $RUN_ROOT"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c 'import torch, transformers, zarr; print(f"torch={torch.__version__} cuda={torch.cuda.is_available()} transformers={transformers.__version__} zarr={zarr.__version__}")'

python - "$PILOT_COMPLETED" "$PILOT_ELAPSED_SECONDS" "$PILOT_GPUS" "$PRODUCTION_GPUS" "$SAFETY_FACTOR" "$WALLTIME_SECONDS" "$TIME_RESERVE_SECONDS" <<'PY'
import sys

pilot_count, pilot_seconds, pilot_gpus, production_gpus, safety, walltime, reserve = sys.argv[1:]
pilot_rate = float(pilot_count) / float(pilot_seconds)
scaled_rate = pilot_rate * int(production_gpus) / int(pilot_gpus)
planning_rate = scaled_rate * float(safety)
usable_seconds = int(walltime) - int(reserve)
capacity = max(0, int(planning_rate * usable_seconds))
print(f"Pilot rate: {pilot_rate:.3f} sequences/second across {pilot_gpus} GPUs")
print(f"Linear {production_gpus}-GPU rate estimate: {scaled_rate:.3f} sequences/second")
print(f"Planning rate after safety factor {float(safety):.2f}: {planning_rate:.3f} sequences/second")
print(f"Approximate 48-hour planning capacity with {reserve}s reserved: {capacity} sequences")
PY

python scripts/predict_esmfold.py \
  --input "$INPUT_PATH" \
  --run-root "$RUN_ROOT" \
  --job-id "$SLURM_JOB_ID" \
  --deadline-epoch "$SLURM_JOB_END_TIME" \
  --time-reserve-seconds "$TIME_RESERVE_SECONDS" \
  --claim-batch-size "$CLAIM_BATCH_SIZE" \
  --sequences-per-second-estimate "$SEQUENCES_PER_SECOND_ESTIMATE" \
  --devices cuda:0,cuda:1,cuda:2,cuda:3 \
  --max-tokens "$MAX_TOKENS" \
  --num-recycles "$NUM_RECYCLES" \
  --chunk-size "$CHUNK_SIZE" \
  --precision float32
