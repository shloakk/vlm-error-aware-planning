"""Exercise the real submission wrapper with local scheduler stand-ins."""
import json
import os
from pathlib import Path
import pwd
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class VADInstallSubmissionTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.course = self.base / 'course'
        self.user_root = self.course / 'students' / pwd.getpwuid(os.getuid()).pw_name
        self.repo = self.user_root / 'cmpe249-project'
        self.artifact = self.user_root / 'cmpe249-senna'
        (self.repo / 'scripts/hpc').mkdir(parents=True)
        (self.repo / 'src').mkdir()
        for name in ('submit_vad_install.sh', 'install_vad.sbatch'):
            shutil.copyfile(ROOT / 'scripts/hpc' / name, self.repo / 'scripts/hpc' / name)
        for name in ('config.py', 'private_workspace.py'):
            shutil.copyfile(ROOT / 'src' / name, self.repo / 'src' / name)
        (self.repo / 'src/__init__.py').touch()
        self.data = self.course / 'datasets/nuscenes/v1.0-trainval'
        self.derived = self.course / 'derived/nuscenes/legacy_2024'
        self.derived.mkdir(parents=True)
        for name in ('samples', 'sweeps', 'maps', 'v1.0-trainval'):
            (self.data / name).mkdir(parents=True)
        for name in ('checkpoints', 'caches/huggingface'):
            (self.artifact / name).mkdir(parents=True)
        settings = {
            'COURSE_ROOT': self.course,
            'USER_ROOT': self.user_root,
            'EXPERIMENT_ROOT': self.artifact,
            'NUSCENES_DATA_ROOT': self.data,
            'NUSCENES_DERIVED_ROOT': self.derived,
            'SENNA_CHECKPOINT_ROOT': self.artifact / 'checkpoints',
            'HF_HOME': self.artifact / 'caches/huggingface',
            'HOST_PYTHON': sys.executable,
        }
        (self.repo / '.env').write_text(''.join(
            f'{key}={shlex.quote(str(value))}\n' for key, value in settings.items()
        ))
        self.bin = self.base / 'bin'
        self.bin.mkdir()
        self.sbatch_calls = self.base / 'sbatch-calls.json'
        self.squeue_calls = self.base / 'squeue-calls.json'
        self.fake_command('squeue', '''import json, os, sys
from pathlib import Path
Path(os.environ['SQUEUE_CALLS']).write_text(json.dumps(sys.argv[1:]))
print(os.environ.get('QUEUE_OUTPUT', ''), end='')
sys.exit(int(os.environ.get('QUEUE_STATUS', '0')))
''')
        self.fake_command('sbatch', '''import json, os, sys
from pathlib import Path
Path(os.environ['SBATCH_CALLS']).write_text(json.dumps(sys.argv[1:]))
print(os.environ.get('SBATCH_RECEIPT', '12345'))
''')
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(('SLURM_', 'PYTHON', 'COURSE_', 'USER_ROOT', 'EXPERIMENT_ROOT', 'BASH_FUNC_'))}
        self.env.update(PATH=str(self.bin) + os.pathsep + os.environ.get('PATH', ''),
                        SBATCH_CALLS=str(self.sbatch_calls), SQUEUE_CALLS=str(self.squeue_calls),
                        USER='copied-foreign-account', PYTHONDONTWRITEBYTECODE='1')

    def fake_command(self, name, body):
        path = self.bin / name
        path.write_text('#!' + sys.executable + '\n' + body)
        path.chmod(0o700)

    def run_submission(self, **settings):
        env = dict(self.env, **settings)
        return subprocess.run(['bash', str(self.repo / 'scripts/hpc/submit_vad_install.sh')],
                              cwd=self.base, env=env, capture_output=True, text=True, timeout=10)

    def test_failed_queue_query_never_submits(self):
        result = self.run_submission(QUEUE_STATUS='1')
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(self.squeue_calls.exists())
        self.assertFalse(self.sbatch_calls.exists())
        self.assertFalse((self.artifact / 'logs').exists())

    def test_pending_installer_never_submits(self):
        result = self.run_submission(QUEUE_OUTPUT='12344 vad-install PD\n')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already pending or running', result.stderr)
        self.assertFalse(self.sbatch_calls.exists())
        self.assertFalse((self.artifact / 'logs').exists())

    def test_success_uses_current_account_private_paths_and_preserves_receipt(self):
        for receipt in ('12345', '12345;cluster'):
            with self.subTest(receipt=receipt):
                result = self.run_submission(SBATCH_RECEIPT=receipt)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                arguments = json.loads(self.sbatch_calls.read_text())
                self.assertIn('--chdir=' + str(self.repo), arguments)
                self.assertIn('--output=' + str(self.artifact / 'logs/vad-install-%j.out'), arguments)
                self.assertIn('--error=' + str(self.artifact / 'logs/vad-install-%j.err'), arguments)
                self.assertEqual(arguments[-1], str(self.repo / 'scripts/hpc/install_vad.sbatch'))
                self.assertIn('--user=' + pwd.getpwuid(os.getuid()).pw_name,
                              json.loads(self.squeue_calls.read_text()))
                self.assertEqual((self.artifact / 'logs/vad-install-12345.jobid').read_text(), receipt + '\n')
                self.assertIn('INSTALL_JOB=12345\n', result.stdout)
                self.assertNotIn('copied-foreign-account', '\n'.join(arguments))

    def test_batch_start_preserves_full_submission_receipt(self):
        result = self.run_submission(SBATCH_RECEIPT='12345;cluster')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.fake_command('module', 'pass\n')
        installer = self.repo / 'scripts/environments/setup_vad.sh'
        installer.parent.mkdir()
        installer.write_text('#!/bin/sh\nprintf "BUILDER_REACHED\\n"\n')
        result = subprocess.run(
            ['bash', str(self.repo / 'scripts/hpc/install_vad.sbatch')],
            cwd=self.base,
            env=dict(self.env, SLURM_JOB_ID='12345', SLURM_SUBMIT_DIR=str(self.repo)),
            capture_output=True, text=True, timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        logs = self.artifact / 'logs'
        self.assertEqual((logs / 'vad-install-12345.jobid').read_text(), '12345;cluster\n')
        self.assertEqual((logs / 'vad-install-12345.runtime.jobid').read_text(), '12345\n')
        self.assertIn('BUILDER_REACHED', (logs / 'vad-install-12345.out').read_text())


if __name__ == '__main__':
    unittest.main()
