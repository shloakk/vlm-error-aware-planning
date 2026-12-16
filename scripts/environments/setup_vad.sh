#!/usr/bin/env bash
# NEW candidate installer, reconstructed from the pinned upstream instructions.
# Package installation is not GPU/model validation. Keep the GPU gate closed.
set +x
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?Run this installer inside a CPU SLURM allocation}"
if [[ -n ${SLURM_JOB_GPUS:-} || -n ${SLURM_STEP_GPUS:-} ||
      ${SLURM_GPUS:-0} != 0 || ${SLURM_GPUS_ON_NODE:-0} != 0 ||
      ${SLURM_JOB_PARTITION:-} != cpuqs ]]; then
  echo 'STOP: VAD installation requires the cpuqs CPU allocation, without GPUs.' >&2
  exit 1
fi
case ${CUDA_VISIBLE_DEVICES:-} in
  ''|-1|NoDevFiles) ;;
  *) echo 'STOP: a visible GPU is incompatible with CPU-only installation.' >&2; exit 1 ;;
esac
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
set -a
source .env
set +a
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
python_bin=${HOST_PYTHON:-python3}

# Resolve aliases and bind the workspace to the actual OS account before writes.
artifact=$("$python_bin" -m src.private_workspace)
export EXPERIMENT_ROOT="$artifact"
"$python_bin" -m src.config
mkdir -p "$artifact/logs"
log=$(mktemp "$artifact/logs/vad-install-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX.log")
# Never trace private shell state. Redact known proxy values from subprocess
# output too, while retaining package URLs needed for provenance.
exec > >("$python_bin" -u -c '
import os, sys
secrets = sorted({v for k, v in os.environ.items() if "proxy" in k.lower() and v}, key=len, reverse=True)
for line in sys.stdin:
    for secret in secrets:
        line = line.replace(secret, "[REDACTED_PROXY]")
    sys.stdout.write(line)
' | tee "$log") 2>&1
printf 'NEW_CANDIDATE_VAD_INSTALLER: GPU validation still required\n'
printf 'Install log: %s\nUTC: ' "$log"; date -u +%FT%TZ
printf 'Job: %s\nHost: ' "$SLURM_JOB_ID"; hostname
printf 'Commit: '; git rev-parse HEAD
printf 'Dirty status:\n'; git status --short
printf 'Installer SHA256: '; sha256sum scripts/environments/setup_vad.sh
printf 'Constraints SHA256: '; sha256sum configs/vad-constraints.txt
exec 9>"$artifact/logs/.vad-setup.lock"
flock -n 9 || { echo 'VAD installation or validation already active' >&2; exit 1; }
trap 'status=$?; printf "VAD candidate installer exit=%s; preserve log and all partial directories: %s\n" "$status" "$log"' EXIT

export PIP_CACHE_DIR="$artifact/caches/pip"
export CONDA_PKGS_DIRS="$artifact/caches/conda-pkgs"
export CONDA_ENVS_PATH="$artifact/caches/conda-envs"
export CONDA_REGISTER_ENVS=false
export CONDA_NO_PLUGINS=true
export XDG_CACHE_HOME="$artifact/caches/xdg-cache"
export XDG_CONFIG_HOME="$artifact/caches/xdg-config"
export XDG_DATA_HOME="$artifact/caches/xdg-data"
export APPTAINER_CACHEDIR="$artifact/caches/apptainer"
export APPTAINER_CONFIGDIR="$artifact/caches/apptainer-config"
# --cleanenv does not disable host-side user bind requests or prefixed
# environment injection. Use only the explicit private mounts below.
unset APPTAINER_BIND APPTAINER_BINDPATH APPTAINER_MOUNT
unset SINGULARITY_BIND SINGULARITY_BINDPATH SINGULARITY_MOUNT
for container_variable in ${!APPTAINERENV_@} ${!SINGULARITYENV_@}; do
  unset "$container_variable"
done
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INPUT=1
export PIP_CONFIG_FILE=/dev/null
export GIT_TERMINAL_PROMPT=0
mkdir -p "$artifact/tmp" \
  "$PIP_CACHE_DIR" "$CONDA_PKGS_DIRS" "$CONDA_ENVS_PATH" \
  "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" \
  "$APPTAINER_CACHEDIR" "$APPTAINER_CONFIGDIR"
attempt=$(mktemp -d "$artifact/tmp/vad-build-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
export TMPDIR="$attempt/tmp" APPTAINER_TMPDIR="$attempt/apptainer-tmp"
mkdir -p "$TMPDIR" "$APPTAINER_TMPDIR" "$attempt/container-work" \
  "$attempt/container-home" "$attempt/wheels" "$attempt/mmdetection3d"
printf 'Preserved build directory: %s\n' "$attempt"
prefix="$artifact/environments/vad"
upstream="$artifact/upstream"
constraints="$repo/configs/vad-constraints.txt"
command -v conda
conda --version
command -v apptainer
apptainer --version

if [[ -e "$prefix" || -L "$prefix" ]]; then
  [[ ${RESUME_VAD_ENV:-0} == 1 ]] || {
    echo 'Existing prefix preserved. Inspect its log, then use RESUME_VAD_ENV=1 for the reviewed partial prefix.' >&2
    exit 1
  }
  [[ -f "$prefix/conda-meta/history" && -x "$prefix/bin/python" ]] || {
    echo 'Existing prefix is not a usable Conda environment; preserve it for diagnosis.' >&2
    exit 1
  }
  "$prefix/bin/python" - <<'PYTHON'
import importlib.metadata as metadata
import sys
assert sys.version_info[:2] == (3, 8), 'Resume requires Python 3.8'
expected = {'torch': '1.9.1+cu111', 'torchvision': '0.10.1+cu111',
            'torchaudio': '0.9.1', 'mmcv-full': '1.4.0', 'mmdet': '2.14.0',
            'mmsegmentation': '0.14.1', 'mmdet3d': '0.17.1', 'numpy': '1.19.5'}
for package, version in expected.items():
    try:
        actual = metadata.version(package)
    except metadata.PackageNotFoundError:
        continue  # An interrupted bootstrap may not have reached this package.
    assert actual == version, f'Resume refused: {package}={actual}, expected {version}'
print('RESUME_METADATA_VERIFIED; missing packages allowed; no GPU/model claim')
PYTHON
  conda list --prefix "$prefix" --explicit
  "$prefix/bin/python" -m pip freeze --all
fi

# Each request has a finite timeout. Exceptions are summarized without printing
# their text, because urllib/proxy errors may contain private URLs.
"$python_bin" - <<'PYTHON'
import concurrent.futures
import urllib.error
import urllib.request
endpoints = {
    'conda-linux': ('https://conda.anaconda.org/conda-forge/linux-64/repodata.json', {200}),
    'conda-noarch': ('https://conda.anaconda.org/conda-forge/noarch/repodata.json', {200}),
    'pypi': ('https://pypi.org/simple/pip/', {200}),
    'pypi-files': ('https://files.pythonhosted.org/', {200, 404}),
    'pytorch-cu111': ('https://download.pytorch.org/whl/torch_stable.html', {200}),
    'mmcv-cu111': ('https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html', {200}),
    'github': ('https://github.com/open-mmlab/mmdetection3d.git', {200, 301, 302}),
    'docker-registry': ('https://registry-1.docker.io/v2/', {200, 401}),
    'docker-auth': ('https://auth.docker.io/token?service=registry.docker.io&scope=repository:nvidia/cuda:pull', {200}),
}
def check(item):
    name, (url, accepted) = item
    # Docker's token endpoint supports GET and can reject HEAD with HTTP 405.
    # Check the status only; never read or print the returned bearer token.
    method = 'GET' if name == 'docker-auth' else 'HEAD'
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=15) as result:
            status = result.status
    except urllib.error.HTTPError as error:
        status = error.code
    except Exception as error:
        print(f'NETWORK {name}: failed ({type(error).__name__})', flush=True)
        return False
    ok = status in accepted
    print(f'NETWORK {name}: HTTP {status}, reachable={ok}', flush=True)
    return ok
with concurrent.futures.ThreadPoolExecutor(max_workers=len(endpoints)) as pool:
    results = list(pool.map(check, endpoints.items()))
if not all(results):
    raise SystemExit('VAD_PACKAGE_NETWORK_BLOCKED; prepare a transfer route before retrying')
print('VAD_PACKAGE_NETWORK_REACHABLE; downloads/resolution remain unverified')
PYTHON
"$python_bin" -m src.upstream --root "$upstream" --verify-only vad
"$python_bin" -m src.upstream --root "$upstream" mmdetection3d

# Reuse only an explicitly selected private image with its recorded SHA256.
# Fresh pulls have new destinations; no previous image or attempt is replaced.
image=$("$python_bin" -m src.private_workspace --build-image)
if [[ -n "$image" ]]; then
  printf 'Reusing checksum-verified build image: %s\n' "$image"
else
  image="$attempt/cuda-11.1.1-cudnn8-devel-ubuntu20.04.sif"
  printf 'Pulling unmodified NVIDIA CUDA 11.1.1 cuDNN8 Ubuntu20.04 development image\n'
  apptainer pull "$image.partial" docker://nvidia/cuda:11.1.1-cudnn8-devel-ubuntu20.04
  [[ ! -e "$image" && ! -L "$image" ]]
  mv -T --no-clobber "$image.partial" "$image"
  [[ ! -e "$image.partial" ]]
fi
sha256sum "$image" | tee "$attempt/image.sha256"
apptainer inspect --json "$image" > "$attempt/image-inspect.json"

# Disable default home/CWD/site/hostfs binds. Only this private artifact tree is
# mounted writable, at its canonical host path. --workdir contains /tmp and
# /var/tmp; explicit --home supplies a private container home without changing
# the host's HOME variable. No --nv or GPU is needed to compile sm_80 kernels.
container=(apptainer exec --cleanenv --contain --no-eval
  --no-mount bind-paths,hostfs,cwd
  --workdir "$attempt/container-work"
  --home "$attempt/container-home:$attempt/container-home"
  --bind "$artifact:$artifact:rw" --pwd "$attempt" "$image")
"${container[@]}" /bin/bash -eu -c '
  test "$HOME" = "$1" && test -w "$HOME"
  echo CONTAINER_PRIVATE_HOME_OK
  test -x /usr/bin/gcc && test -x /usr/bin/g++
  test -x /usr/local/cuda/bin/nvcc
  /usr/bin/gcc --version
  /usr/bin/g++ --version
  /usr/local/cuda/bin/nvcc --version
  ldd --version
' -- "$attempt/container-home"
if [[ ! -e "$prefix" ]]; then
  conda create --yes --solver classic --prefix "$prefix" --override-channels \
    --channel https://conda.anaconda.org/conda-forge --no-default-packages \
    python=3.8 pip
fi
"$prefix/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 8); print(sys.version)'
# Fail early if this Conda Python cannot execute in the unmodified image (for
# example a missing libcrypt). Preserve the prefix; do not improvise sysroot fixes.
"${container[@]}" "$prefix/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 8); print("CONTAINER_PYTHON_OK", sys.version)'
pip_install() {
  "$prefix/bin/python" -m pip install --timeout 30 --retries 2 \
    --index-url https://pypi.org/simple -c "$constraints" "$@"
}
pip_install pip==23.1.2 setuptools==61.2.0 wheel==0.38.4
pip_install --only-binary=torch,torchvision,torchaudio \
  torch==1.9.1+cu111 torchvision==0.10.1+cu111 torchaudio==0.9.1 \
  -f https://download.pytorch.org/whl/torch_stable.html
pip_install --only-binary=numpy,numba,llvmlite \
  numpy==1.19.5 numba==0.48.0 llvmlite==0.31.0
pip_install --only-binary=mmcv-full mmcv-full==1.4.0 \
  -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.9.0/index.html
# pycocotools 2.0.6's isolated build permits a newer, incompatible toolchain.
# This is an explicit build-tool pin, not a change to the released runtime pins.
# Use the installed NumPy 1.19.5 headers rather than isolated build dependencies.
pip_install --only-binary=Cython Cython==0.29.36
pip_install --no-build-isolation pycocotools==2.0.6
pip_install mmdet==2.14.0 mmsegmentation==0.14.1 timm==0.6.12 nuscenes-devkit==1.1.9
# Install the pinned project's actual dependency declarations. They include
# networkx<2.3 and trimesh==2.35.39, which are easy to miss in a manual rebuild.
pip_install --only-binary=numba,llvmlite -r "$upstream/mmdetection3d/requirements/runtime.txt"
# Satisfy setup_requires before the offline build; this file belongs to the
# verified source revision rather than a guessed modern build dependency set.
pip_install -r "$upstream/mmdetection3d/requirements/build.txt"
git -C "$upstream/mmdetection3d" archive HEAD | tar -x -C "$attempt/mmdetection3d"
cp "$constraints" "$attempt/vad-constraints.txt"
cat > "$attempt/build-mmdet3d.sh" <<'BUILD'
#!/bin/bash
set -euo pipefail
prefix=$1
attempt=$2
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export TMPDIR="$attempt/tmp" PIP_CACHE_DIR="$attempt/pip-cache"
export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
export CUDA_HOME=/usr/local/cuda FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=2
export CC=/usr/bin/gcc CXX=/usr/bin/g++
export PATH="$prefix/bin:/usr/local/cuda/bin:/usr/bin:/bin"
unset PYTHONPATH PYTHONHOME
cd "$attempt/mmdetection3d"
"$prefix/bin/python" - <<'PYTHON'
import torch
assert torch.__version__ == '1.9.1+cu111'
assert torch.version.cuda == '11.1'
print('BUILD_TORCH_OK; no GPU execution requested', torch.__version__, torch.version.cuda)
PYTHON
# No resolver/network activity is permitted inside the build container.
"$prefix/bin/python" -m pip wheel --no-index --no-deps --no-build-isolation \
  -c "$attempt/vad-constraints.txt" --wheel-dir "$attempt/wheels" .
BUILD
"${container[@]}" /bin/bash "$attempt/build-mmdet3d.sh" "$prefix" "$attempt"
shopt -s nullglob
wheels=("$attempt/wheels/"mmdet3d-0.17.1-*.whl)
[[ ${#wheels[@]} == 1 ]] || { echo 'Expected exactly one MMDetection3D 0.17.1 wheel' >&2; exit 1; }
sha256sum "${wheels[0]}" | tee "$attempt/wheel.sha256"
# Reinstall on explicit resume too: this wheel is tied to the recorded source
# revision and builder, whereas package version metadata alone cannot prove it.
pip_install --no-index --no-deps --force-reinstall "${wheels[0]}"
"$python_bin" -m src.upstream --root "$upstream" --verify-only vad mmdetection3d
conda list --prefix "$prefix" --explicit > "$attempt/conda-explicit.txt"
cat "$attempt/conda-explicit.txt"
"$prefix/bin/python" -m pip freeze --all > "$attempt/pip-freeze.txt"
"$prefix/bin/python" scripts/environments/probe.py vad --packages-only --upstream "$upstream/vad"
printf 'VAD_CANDIDATE_INSTALL_OK; require native one-GPU job COMPLETED/0:0 and VAD_IMPORTS_OK before config preparation.\n'
