# Runtime environments

Senna and VAD require separate runtimes.

## Senna

The Senna inference environment uses Python 3.10, PyTorch 2.0.1 with CUDA 11.8,
torchvision 0.15.2, and transformers 4.31.0. The selected inference profile is
derived from the pinned upstream requirements; training-only packages are not
installed.

```bash
bash scripts/environments/setup_senna.sh
```

If a reviewed partial prefix already exists, set `RESUME_SENNA_ENV=1`. The
installer validates Python and PyTorch versions before reusing it.

## VAD

VAD uses a persistent Conda prefix with Python 3.8, PyTorch 1.9.1 with CUDA
11.1, MMCV-full 1.4.0, MMDetection 2.14.0, and MMDetection3D 0.17.1. The legacy
CUDA extensions are compiled in an unmodified CUDA 11.1 development image;
the resulting environment runs directly under SLURM.

```bash
srun --partition=cpuqs --account="$SLURM_ACCOUNT" --qos="$SLURM_QOS" \
  --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G --time=01:30:00 \
  --chdir="$PWD" bash scripts/environments/setup_vad.sh

sbatch scripts/hpc/setup_vad.sbatch  # one-GPU runtime validation
```

The installer stores packages, source checkouts, and caches under
`EXPERIMENT_ROOT`. It must run inside a CPU SLURM allocation. Load the cluster's
Conda module before invoking it, and keep any required HTTP proxy exports in
the submitting shell or ignored `.env` file. Do not build on the login node.

The installer was reconstructed from the documented package pins and the
container recipe because the original installation script was not included in
the handoff repository. It is a candidate reconstruction, not evidence that
Parth's environment has been reproduced exactly. It uses an unmodified CUDA
development image to build the pinned MMDetection3D source, then installs the
wheel into the private native Conda prefix. It does not create a custom runtime
container or modify the pinned upstream source in place.

Preserve a failed prefix and its installation logs. After inspection, pass
`RESUME_VAD_ENV=1` inside the CPU allocation to resume a partial installation;
do not delete the environment or start concurrent installers.

The installer builds `pycocotools==2.0.6` without isolation using NumPy 1.19.5
and the explicitly selected build tool Cython 0.29.36. Its unrestricted isolated
build failed on the cluster; this build-tool pin is recorded in the package
freeze and does not change the required runtime versions.

An inspected partial installation can reuse a completed private CUDA SIF by
exporting both `VAD_BUILD_IMAGE` (absolute path inside `EXPERIMENT_ROOT`) and
`VAD_BUILD_IMAGE_SHA256` (the digest recorded in the earlier `image.sha256`).
The file's checksum and container toolchain are verified again. The existing
image and all failed build attempts are preserved; every resume creates a new
build directory and log.

The CPU installation's package check does not establish GPU compatibility.
The existing GPU validation job must still pass actual CUDA execution, MMCV
ops, the VAD plugin, pinned package versions, and dependency consistency with
`VAD_IMPORTS_OK` before preparing any adapter configuration. The shared Senna
training-split audit file is needed for configuration preparation, not
environment setup. Adapter configuration must also await the cache-aligned
training annotation published by the team lead. Real-prediction evaluation
requires the team's training-derived fixed fallback.

Each teammate can use the installer with their own ignored `.env`. It derives
the account name from the OS identity and requires the repository and artifact
root to be inside `COURSE_ROOT/students/<account>`, owned by that account.
`COURSE_ROOT` defaults to `/data/cmpe249-fa26`; `/fs/atipa/data` aliases are
resolved before validation. If `USER_ROOT` is set, it must match that account's
root. Copying a teammate's paths is rejected before artifact creation. Neither
the installer nor the launcher selects or changes the experimental condition.

After preparing your private workspace and exporting any required proxy in the
current HPC shell, submit the CPU installation with:

```bash
bash scripts/hpc/submit_vad_install.sh
```

The submitter records the job ID and directs Slurm output to
`$EXPERIMENT_ROOT/logs/vad-install-<job-id>.out` and `.err`. It stops if an
installation job is already pending or running. Inspect failed logs before
resuming. The package pins, source revisions, and separate GPU validation gate
are identical for C1, C2, and C3. This installer is still awaiting end-to-end HPC
and GPU validation; successful local checks alone do not establish readiness.
