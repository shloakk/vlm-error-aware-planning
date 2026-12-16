#!/usr/bin/env bash
# Submit only the private CPU environment build, with preserved job receipts.
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
set -a
source .env
set +a
export PYTHONDONTWRITEBYTECODE=1
python_bin=${HOST_PYTHON:-python3}
artifact=$("$python_bin" -m src.private_workspace)
"$python_bin" -m src.config

# A scheduler query failure must stop submission, not be mistaken for an empty
# queue. Include the names used by the earlier C3 launchers during migration.
pending=$(squeue --noheader --user="$(id -un)" \
  --name=vad-install,c1-vad-install,c2-vad-install,c3-vad-install,c3-vad-setup)
if [[ -n "$pending" ]]; then
  printf 'STOP: an environment installation is already pending or running:\n%s\n' "$pending" >&2
  exit 1
fi
mkdir -p "$artifact/logs"
receipt=$(sbatch --parsable --export=ALL --chdir="$repo" \
  --output="$artifact/logs/vad-install-%j.out" \
  --error="$artifact/logs/vad-install-%j.err" \
  "$repo/scripts/hpc/install_vad.sbatch")
job_id=${receipt%%;*}
[[ "$job_id" =~ ^[0-9]+$ ]] || {
  printf 'Unexpected scheduler receipt; inspect the queue before retrying: %s\n' "$receipt" >&2
  exit 1
}
printf '%s\n' "$receipt" > "$artifact/logs/vad-install-$job_id.jobid"
printf 'INSTALL_JOB=%s\nSTDOUT=%s\nSTDERR=%s\n' "$job_id" \
  "$artifact/logs/vad-install-$job_id.out" "$artifact/logs/vad-install-$job_id.err"
