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
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:?Set CAMPAIGN_ROOT to a persistent shared directory with sufficient capacity}"
BATCH_ID="${BATCH_ID:-1}"
BATCH_SIZE="${BATCH_SIZE:-2773415}"
BASE_SEED="${BASE_SEED:-42}"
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
if [[ ! "$BATCH_ID" =~ ^[1-9][0-9]*$ ]]; then
  echo "BATCH_ID must be a positive integer: $BATCH_ID" >&2
  exit 2
fi
if [[ ! "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "BATCH_SIZE must be a positive integer: $BATCH_SIZE" >&2
  exit 2
fi
if [[ ! "$BASE_SEED" =~ ^[0-9]+$ ]]; then
  echo "BASE_SEED must be a non-negative integer: $BASE_SEED" >&2
  exit 2
fi

printf -v BATCH_LABEL '%05d' "$BATCH_ID"
INPUT_DIR="$CAMPAIGN_ROOT/inputs"
INPUT_PATH="$INPUT_DIR/ab42-batch-${BATCH_LABEL}.parquet"
RUN_ROOT="$CAMPAIGN_ROOT/runs/ab42-batch-${BATCH_LABEL}"
PILOT_INPUT_PATH="$PROJECT_DIR/data/test-fixtures/ab42-triplet-pilot.parquet"
if [[ ! -f "$PILOT_INPUT_PATH" ]]; then
  echo "Pilot Parquet needed to exclude its ranks is missing: $PILOT_INPUT_PATH" >&2
  exit 2
fi

mkdir -p "$INPUT_DIR" "$RUN_ROOT"

report_path_filesystem() {
  local path="$1" label="$2" fs_type
  fs_type="$(stat -f -c '%T' -- "$path")"
  echo "$label filesystem: $fs_type ($path)"
}

source /etc/profile.d/modules.sh
module purge
module load gpu
module load slurm
eval "$(micromamba shell hook --shell bash)"
micromamba activate "$ENV_NAME"

export PYTHONPATH="$PROJECT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f "$INPUT_PATH" ]]; then
  echo "Reusing batch $BATCH_ID input: $INPUT_PATH"
else
  exclude_args=(--exclude "$PILOT_INPUT_PATH")
  for ((prior_id = 1; prior_id < BATCH_ID; prior_id++)); do
    printf -v prior_label '%05d' "$prior_id"
    prior_input="$INPUT_DIR/ab42-batch-${prior_label}.parquet"
    if [[ ! -f "$prior_input" ]]; then
      echo "Cannot create batch $BATCH_ID: earlier batch input is missing: $prior_input" >&2
      exit 2
    fi
    exclude_args+=(--exclude "$prior_input")
  done
  batch_seed=$((BASE_SEED + BATCH_ID))
  echo "Generating batch $BATCH_ID with $BATCH_SIZE unique triplet permutations (seed $batch_seed)"
  if ! python scripts/generate_ab42_triplet_permutations.py \
    --output "$INPUT_PATH" \
    --count "$BATCH_SIZE" \
    --seed "$batch_seed" \
    "${exclude_args[@]}"; then
    if [[ -f "$INPUT_PATH" ]]; then
      echo "Another submission created the deterministic batch input: $INPUT_PATH"
    else
      exit 1
    fi
  fi
fi

input_rows="$(python -c 'import pyarrow.parquet as pq, sys; print(pq.ParquetFile(sys.argv[1]).metadata.num_rows)' "$INPUT_PATH")"
if [[ "$input_rows" != "$BATCH_SIZE" ]]; then
  echo "Batch $BATCH_ID already has $input_rows rows, but BATCH_SIZE is $BATCH_SIZE; keep the original batch size for this ID" >&2
  exit 2
fi

report_path_filesystem "$INPUT_PATH" "Input"
report_path_filesystem "$RUN_ROOT" "Run root"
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

echo "Batch input: $INPUT_PATH"
echo "Batch run root: $RUN_ROOT"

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
