#!/bin/bash
#SBATCH --job-name=lustre-quota-check
#SBATCH --partition=shared
#SBATCH --constraint="lustre"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --account=utk154
#SBATCH --time=00:05:00
#SBATCH --output=lustre-quota-%j.out
#SBATCH --error=lustre-quota-%j.err

set -euo pipefail

QUOTA_PATH="${QUOTA_PATH:?Set QUOTA_PATH to an existing Lustre path}"
fs_type="$(stat -f -c '%T' -- "$QUOTA_PATH")"
if [[ "$fs_type" != "lustre" ]]; then
  echo "Quota path must be on Lustre (found $fs_type): $QUOTA_PATH" >&2
  exit 2
fi

echo "Host: $(hostname)"
echo "Slurm job: $SLURM_JOB_ID"
echo "Quota path filesystem: $fs_type ($QUOTA_PATH)"
echo "User: $USER"
echo "User quota:"
lfs quota -h -v -u "$USER" "$QUOTA_PATH"

if [[ -n "${PROJECT_GROUP:-}" ]]; then
  echo "Project group: $PROJECT_GROUP"
  echo "Group quota:"
  lfs quota -h -v -g "$PROJECT_GROUP" "$QUOTA_PATH"
else
  echo "PROJECT_GROUP is unset; group quota was not queried."
fi
