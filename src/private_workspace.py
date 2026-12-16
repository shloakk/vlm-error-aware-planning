"""Validate a teammate's private HPC workspace without creating any files."""
import argparse
import hashlib
import os
from pathlib import Path
import pwd
import re
import sys


WRITABLE_SUFFIXES = (
    'logs', 'tmp', 'caches', 'environments', 'upstream',
    'caches/pip', 'caches/conda-pkgs', 'caches/apptainer',
    'caches/xdg-cache', 'caches/xdg-config', 'caches/xdg-data',
    'caches/apptainer-config', 'caches/conda-envs',
    'environments/vad', 'upstream/vad', 'upstream/mmdetection3d',
    'logs/.vad-setup.lock',
)


def _directory(value, name):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f'{name} must be an absolute directory')
    path = path.resolve(strict=True)
    if not path.is_dir():
        raise ValueError(f'{name} must be a directory')
    return path


def validate_private_workspace(repository, env=None):
    """Return canonical EXPERIMENT_ROOT after checking the current OS identity."""
    env = os.environ if env is None else env
    uid = os.getuid()
    username = pwd.getpwuid(uid).pw_name
    if not username or username in ('.', '..') or Path(username).name != username:
        raise ValueError('OS account username must be one path component')
    course = _directory(env.get('COURSE_ROOT', '/data/cmpe249-fa26'), 'COURSE_ROOT')
    root = _directory(course / 'students' / username, 'private user root')
    if root.stat().st_uid != uid:
        raise ValueError('Private user root must be owned by the current OS user')
    if 'USER_ROOT' in env and _directory(env['USER_ROOT'], 'USER_ROOT') != root:
        raise ValueError('USER_ROOT must resolve to the current OS user private root')
    repo = _directory(repository, 'repository')
    artifact = _directory(env['EXPERIMENT_ROOT'], 'EXPERIMENT_ROOT')
    for name, path in [('repository', repo), ('EXPERIMENT_ROOT', artifact)]:
        if root not in path.parents:
            raise ValueError(f'{name} must be strictly inside the current OS user private root')
    for suffix in WRITABLE_SUFFIXES:
        if artifact not in (artifact / suffix).resolve().parents:
            raise ValueError(f'Writable path escapes EXPERIMENT_ROOT: {suffix}')
    return artifact


def validate_build_image(artifact, env=None):
    """Validate an explicitly reused private SIF against its recorded checksum."""
    env = os.environ if env is None else env
    image = env.get('VAD_BUILD_IMAGE', '')
    expected = env.get('VAD_BUILD_IMAGE_SHA256', '')
    if not image and not expected:
        return None
    if not image or not expected:
        raise ValueError('VAD_BUILD_IMAGE and VAD_BUILD_IMAGE_SHA256 must be supplied together')
    if not re.fullmatch(r'[0-9a-fA-F]{64}', expected):
        raise ValueError('VAD_BUILD_IMAGE_SHA256 must be a 64-character SHA256 digest')
    image = Path(image)
    if not image.is_absolute():
        raise ValueError('VAD_BUILD_IMAGE must be absolute')
    image = image.resolve(strict=True)
    if artifact.resolve(strict=True) not in image.parents or not image.is_file():
        raise ValueError('VAD_BUILD_IMAGE must be a regular file inside EXPERIMENT_ROOT')
    digest = hashlib.sha256()
    with image.open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected.lower():
        raise ValueError('VAD_BUILD_IMAGE checksum mismatch; preserve the file for inspection')
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repository', type=Path, default=Path.cwd())
    parser.add_argument('--build-image', action='store_true',
                        help='Print a verified reusable image path, or an empty line if unset')
    args = parser.parse_args()
    try:
        artifact = validate_private_workspace(args.repository)
        print((validate_build_image(artifact) or '') if args.build_image else artifact)
    except (KeyError, OSError, ValueError) as error:
        print(f'Private workspace error: {error}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
