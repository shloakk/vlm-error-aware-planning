"""Reject installations on login nodes or GPU allocations before any writes."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class VADInstallerGuardTests(unittest.TestCase):
    def assert_rejected_before_configuration(self, allocation):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / "scripts/environments/setup_vad.sh"
            script.parent.mkdir(parents=True)
            shutil.copyfile(ROOT / "scripts/environments/setup_vad.sh", script)
            sourced = root / "configuration-was-sourced"
            (root / ".env").write_text("touch '" + str(sourced) + "'\n")
            env = {
                name: value for name, value in os.environ.items()
                if not name.startswith("SLURM_")
                and name != "CUDA_VISIBLE_DEVICES"
            }
            env.update(allocation)
            result = subprocess.run(
                ["bash", str(script)], cwd=root, env=env,
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(result.returncode, 0, result.stdout)
            self.assertFalse(sourced.exists(), result.stdout + result.stderr)
            self.assertFalse((root / "logs").exists())

    def test_login_node_rejected_before_configuration(self):
        self.assert_rejected_before_configuration({})

    def test_gpu_allocation_rejected_even_with_no_visible_devices(self):
        self.assert_rejected_before_configuration({
            "SLURM_JOB_ID": "123",
            "SLURM_JOB_PARTITION": "cpuqs",
            "SLURM_JOB_GPUS": "0",
            "CUDA_VISIBLE_DEVICES": "",
        })

    def test_gpu_count_rejected_without_device_ids(self):
        self.assert_rejected_before_configuration({
            "SLURM_JOB_ID": "123",
            "SLURM_JOB_PARTITION": "cpuqs",
            "SLURM_GPUS_ON_NODE": "1",
            "CUDA_VISIBLE_DEVICES": "",
        })


if __name__ == "__main__":
    unittest.main()
