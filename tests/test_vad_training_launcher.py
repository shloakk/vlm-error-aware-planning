from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


class VADTrainingLauncherTests(unittest.TestCase):
    def test_disables_upstream_in_training_validation(self):
        launcher = (ROOT / "scripts/hpc/vad_train_adapter.sbatch").read_text()
        self.assertIn("--no-validate", launcher)
        self.assertIn('"$vad_root/tools/train.py"', launcher)

    def test_preloads_distutils_version_for_legacy_torch_tensorboard(self):
        launcher = (ROOT / "scripts/hpc/vad_train_adapter.sbatch").read_text()
        entrypoint = (ROOT / "scripts/hpc/vad_train_entrypoint.py").read_text()

        self.assertIn('"$train_entrypoint" "$vad_root/tools/train.py"', launcher)
        self.assertIn("import distutils.version", entrypoint)
        self.assertIn('runpy.run_path(train_script, run_name="__main__")', entrypoint)

    def test_suppresses_repeated_shapely_runtime_warning(self):
        launcher = (ROOT / "scripts/hpc/vad_train_adapter.sbatch").read_text()
        self.assertIn("shapely.set_operations", launcher)


if __name__ == "__main__":
    unittest.main()
