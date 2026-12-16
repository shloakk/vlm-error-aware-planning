"""Private paths must follow the OS account rather than copied shell values."""
import contextlib
import io
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.private_workspace import main, validate_private_workspace


class PrivateWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.course = Path(self.temporary.name) / 'course'
        self.course.mkdir()
        self.uid = os.getuid()

    def workspace(self, username):
        root = self.course / 'students' / username
        repo = root / 'cmpe249-project'
        artifact = root / 'cmpe249-senna'
        repo.mkdir(parents=True)
        artifact.mkdir()
        return repo, artifact, {
            'COURSE_ROOT': str(self.course),
            'EXPERIMENT_ROOT': str(artifact),
            'USER': 'copied-foreign-username',
        }

    def validate(self, username, repo, env, uid=None):
        with patch('src.private_workspace.os.getuid', return_value=self.uid if uid is None else uid), \
             patch('src.private_workspace.pwd.getpwuid', return_value=SimpleNamespace(pw_name=username)):
            return validate_private_workspace(repo, env)

    def test_two_teammates_derive_their_own_roots(self):
        for username in ('teammate-one', 'teammate-two'):
            with self.subTest(username=username):
                repo, artifact, env = self.workspace(username)
                self.assertEqual(self.validate(username, repo, env), artifact.resolve())

    def test_course_and_explicit_user_root_aliases_are_accepted(self):
        repo, artifact, env = self.workspace('teammate')
        alias = Path(self.temporary.name) / 'data-alias'
        alias.symlink_to(self.course, target_is_directory=True)
        env.update(COURSE_ROOT=str(alias), USER_ROOT=str(alias / 'students/teammate'),
                   EXPERIMENT_ROOT=str(alias / 'students/teammate/cmpe249-senna'))
        self.assertEqual(self.validate('teammate', repo, env), artifact.resolve())

    def test_copied_foreign_user_root_is_rejected(self):
        repo, _, env = self.workspace('teammate')
        foreign_repo, _, _ = self.workspace('foreign')
        env['USER_ROOT'] = str(foreign_repo.parent)
        with self.assertRaisesRegex(ValueError, 'USER_ROOT must resolve'):
            self.validate('teammate', repo, env)

    def test_foreign_repository_and_artifact_are_rejected(self):
        repo, _, env = self.workspace('teammate')
        foreign_repo, foreign_artifact, _ = self.workspace('foreign')
        with self.assertRaisesRegex(ValueError, 'repository must be strictly inside'):
            self.validate('teammate', foreign_repo, env)
        env['EXPERIMENT_ROOT'] = str(foreign_artifact)
        with self.assertRaisesRegex(ValueError, 'EXPERIMENT_ROOT must be strictly inside'):
            self.validate('teammate', repo, env)

    def test_shared_output_is_rejected(self):
        repo, _, env = self.workspace('teammate')
        shared = self.course / 'students/shared'
        shared.mkdir()
        env['EXPERIMENT_ROOT'] = str(shared)
        with self.assertRaisesRegex(ValueError, 'EXPERIMENT_ROOT must be strictly inside'):
            self.validate('teammate', repo, env)

    def test_root_owned_by_another_uid_is_rejected(self):
        repo, _, env = self.workspace('teammate')
        with self.assertRaisesRegex(ValueError, 'must be owned'):
            self.validate('teammate', repo, env, uid=self.uid + 1)

    def test_nested_writable_symlink_escape_is_rejected(self):
        for suffix in ('caches/pip', 'upstream/vad', 'logs/.vad-setup.lock'):
            with self.subTest(suffix=suffix):
                username = 'teammate-' + suffix.replace('/', '-')
                repo, artifact, env = self.workspace(username)
                link = artifact / suffix
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(self.course / 'outside-artifact')
                with self.assertRaisesRegex(ValueError, 'Writable path escapes'):
                    self.validate(username, repo, env)

    def test_cli_prints_only_canonical_artifact_path(self):
        repo, artifact, env = self.workspace('teammate')
        output = io.StringIO()
        with patch.dict(os.environ, env, clear=True), \
             patch('src.private_workspace.os.getuid', return_value=self.uid), \
             patch('src.private_workspace.pwd.getpwuid', return_value=SimpleNamespace(pw_name='teammate')), \
             patch('sys.argv', ['private_workspace', '--repository', str(repo)]), \
             contextlib.redirect_stdout(output):
            self.assertEqual(main(), 0)
        self.assertEqual(output.getvalue(), str(artifact.resolve()) + '\n')


if __name__ == '__main__':
    unittest.main()
