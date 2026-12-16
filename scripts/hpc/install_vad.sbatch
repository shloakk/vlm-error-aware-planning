#!/bin/bash -l
#SBATCH --job-name=vad-install
#SBATCH --partition=cpuqs
#SBATCH --account=coe
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --export=ALL

# Phase 4 CPU installation only. Does not submit GPU or training jobs.
# Prefer submit_vad_install.sh, which supplies private paths before submission.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this launcher through sbatch}"
cd "${SLURM_SUBMIT_DIR:?Submit from your private project repository}"
set -a
source .env
set +a
export PYTHONDONTWRITEBYTECODE=1
artifact=$("${HOST_PYTHON:-python3}" -m src.private_workspace)
mkdir -p "$artifact/logs"
exec >> "$artifact/logs/vad-install-$SLURM_JOB_ID.out" 2>> "$artifact/logs/vad-install-$SLURM_JOB_ID.err"
printf '%s\n' "$SLURM_JOB_ID" > "$artifact/logs/vad-install-$SLURM_JOB_ID.runtime.jobid"
printf 'INSTALL_JOB=%s\n' "$SLURM_JOB_ID"
module load miniconda3/3
exec bash scripts/environments/setup_vad.sh
