import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/align_vad_annotation.py"


class VADAnnotationAlignmentTests(unittest.TestCase):
    def test_filters_in_source_order_and_preserves_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "source.pkl"
            cache = root / "cache.jsonl"
            output = root / "aligned.pkl"
            with annotation.open("wb") as handle:
                pickle.dump(
                    {"infos": [{"token": "a"}, {"token": "b"}, {"token": "c"}],
                     "metadata": {"version": "test"}},
                    handle,
                    protocol=4,
                )
            cache.write_text(
                json.dumps({"token": "c"}) + "\n" +
                json.dumps({"token": "a"}) + "\n"
            )

            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--annotation", str(annotation),
                 "--cache", str(cache), "--output", str(output)],
                check=True, text=True, capture_output=True,
            )
            self.assertIn("TRAIN_ALIGNMENT_OK", result.stdout)
            with output.open("rb") as handle:
                aligned = pickle.load(handle)
            self.assertEqual([row["token"] for row in aligned["infos"]], ["a", "c"])
            self.assertEqual(aligned["metadata"], {"version": "test"})

    def test_rejects_cache_token_missing_from_annotation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            annotation = root / "source.pkl"
            cache = root / "cache.jsonl"
            output = root / "aligned.pkl"
            with annotation.open("wb") as handle:
                pickle.dump([{"token": "a"}], handle, protocol=4)
            cache.write_text(json.dumps({"token": "missing"}) + "\n")
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "--annotation", str(annotation),
                 "--cache", str(cache), "--output", str(output)],
                text=True, capture_output=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing 1 cache tokens", result.stderr)


if __name__ == "__main__":
    unittest.main()
