"""Verify explicit image reuse against real private files and checksums."""
import hashlib
import os
from pathlib import Path
import pwd
import subprocess
import sys
import tempfile
import unittest

from src.private_workspace import validate_build_image


ROOT = Path(__file__).resolve().parents[1]


class VADBuildImageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.course = self.base / 'course'
        user_root = self.course / 'students' / pwd.getpwuid(os.getuid()).pw_name
        self.repo = user_root / 'cmpe249-project'
        self.artifact = user_root / 'cmpe249-senna'
        self.repo.mkdir(parents=True)
        (self.artifact / 'tmp/previous-build').mkdir(parents=True)
        self.image = self.artifact / 'tmp/previous-build/cuda.sif'
        self.content = b'preserved private image fixture\x00\xff\n'
        self.image.write_bytes(self.content)
        self.digest = hashlib.sha256(self.content).hexdigest()
        self.env = {'VAD_BUILD_IMAGE': str(self.image), 'VAD_BUILD_IMAGE_SHA256': self.digest}

    def test_unset_image_is_optional(self):
        self.assertIsNone(validate_build_image(self.artifact, {}))
        self.assertIsNone(validate_build_image(self.artifact, {
            'VAD_BUILD_IMAGE': '', 'VAD_BUILD_IMAGE_SHA256': ''}))

    def test_valid_image_accepts_recorded_digest_without_modifying_file(self):
        before = self.image.stat()
        for digest in (self.digest, self.digest.upper()):
            with self.subTest(digest=digest):
                self.assertEqual(validate_build_image(self.artifact,
                                 dict(self.env, VAD_BUILD_IMAGE_SHA256=digest)), self.image)
        after = self.image.stat()
        self.assertEqual(self.image.read_bytes(), self.content)
        self.assertEqual((after.st_ino, after.st_size, after.st_mtime_ns),
                         (before.st_ino, before.st_size, before.st_mtime_ns))

    def test_image_and_digest_must_be_supplied_together(self):
        for env in ({'VAD_BUILD_IMAGE': str(self.image)},
                    {'VAD_BUILD_IMAGE_SHA256': self.digest}):
            with self.subTest(env=env), self.assertRaisesRegex(ValueError, 'supplied together'):
                validate_build_image(self.artifact, env)

    def test_malformed_digest_is_rejected(self):
        for digest in ('a' * 63, 'a' * 65, 'g' * 64, self.digest + '\n', 'sha256:' + self.digest):
            with self.subTest(digest=digest), self.assertRaisesRegex(ValueError, '64-character SHA256'):
                validate_build_image(self.artifact, dict(self.env, VAD_BUILD_IMAGE_SHA256=digest))

    def test_wrong_checksum_preserves_image(self):
        before = self.image.stat()
        with self.assertRaisesRegex(ValueError, 'checksum mismatch; preserve'):
            validate_build_image(self.artifact, dict(self.env, VAD_BUILD_IMAGE_SHA256='0' * 64))
        self.assertEqual(self.image.read_bytes(), self.content)
        self.assertEqual(self.image.stat().st_mtime_ns, before.st_mtime_ns)

    def test_external_file_and_private_symlink_escape_are_rejected(self):
        outside = self.base / 'outside.sif'
        outside.write_bytes(self.content)
        link = self.artifact / 'external-image.sif'
        link.symlink_to(outside)
        for path in (outside, link):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'inside EXPERIMENT_ROOT'):
                validate_build_image(self.artifact, dict(self.env, VAD_BUILD_IMAGE=str(path)))
        self.assertTrue(link.is_symlink())
        self.assertEqual(outside.read_bytes(), self.content)

    def test_missing_image_raises_without_creating_file(self):
        missing = self.artifact / 'missing.sif'
        with self.assertRaises(FileNotFoundError):
            validate_build_image(self.artifact, dict(self.env, VAD_BUILD_IMAGE=str(missing)))
        self.assertFalse(missing.exists())

    def test_relative_image_and_directory_are_rejected(self):
        for path, message in [('relative.sif', 'must be absolute'),
                              (str(self.image.parent), 'regular file')]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, message):
                validate_build_image(self.artifact, dict(self.env, VAD_BUILD_IMAGE=path))

    def cli(self, image_env):
        env = {key: value for key, value in os.environ.items()
               if key not in ('VAD_BUILD_IMAGE', 'VAD_BUILD_IMAGE_SHA256', 'USER_ROOT')}
        env.update(COURSE_ROOT=str(self.course), EXPERIMENT_ROOT=str(self.artifact),
                   PYTHONDONTWRITEBYTECODE='1', **image_env)
        return subprocess.run([sys.executable, '-m', 'src.private_workspace',
                               '--repository', str(self.repo), '--build-image'],
                              cwd=ROOT, env=env, text=True, capture_output=True, timeout=10)

    def test_cli_outputs_only_verified_path_or_empty_line(self):
        for env, expected in ((self.env, str(self.image) + '\n'), ({}, '\n')):
            with self.subTest(env=env):
                result = self.cli(env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout, expected)
                self.assertEqual(result.stderr, '')

    def test_cli_checksum_error_emits_no_usable_path(self):
        result = self.cli(dict(self.env, VAD_BUILD_IMAGE_SHA256='0' * 64))
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, '')
        self.assertIn('checksum mismatch', result.stderr)
        self.assertEqual(self.image.read_bytes(), self.content)


if __name__ == '__main__':
    unittest.main()
