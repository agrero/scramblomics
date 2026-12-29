#!/bin/bash
#SBATCH --job-name=sequence-profile
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --account=utk154
#SBATCH --time=00:30:00
#SBATCH --output=sequence-profile-%j.out
#SBATCH --error=sequence-profile-%j.err

set -euo pipefail

PROJECT_DIR="${PROJECT_DIR:-$SLURM_SUBMIT_DIR}"
INPUT_PATH="${INPUT_PATH:?Set INPUT_PATH to the stable sequence input}"
MAX_TOKENS="${MAX_TOKENS:-512}"
ENV_NAME="${ENV_NAME:-scramblomics}"

cd "$PROJECT_DIR"

input_fs_type="$(stat -f -c '%T' -- "$INPUT_PATH")"
echo "Input filesystem: $input_fs_type ($INPUT_PATH)"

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
echo "Input: $INPUT_PATH"
python --version

python scripts/profile_sequence_input.py \
  --input "$INPUT_PATH" \
  --max-tokens "$MAX_TOKENS"
