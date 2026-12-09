import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/decision_matrix.py"


class DecisionMatrixTests(unittest.TestCase):
    def test_saved_baselines_and_input_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            def report(values):
                rows = [{"expected": "wait", "baseline": value} for value in values]
                path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
                return subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True)

            valid = report([None, {"choice": "buy"}])
            self.assertEqual(valid.returncode, 0)
            result = json.loads(valid.stdout)
            self.assertEqual(result["unavailable"], 1)
            self.assertEqual(result["expected_by_predicted"]["wait"]["buy"], 1)
            for malformed in ("buy", "", False, [], {"choice": "other"}):
                with self.subTest(malformed=malformed):
                    bad = report([malformed])
                    self.assertEqual(bad.returncode, 2)
                    self.assertEqual(bad.stdout, b"")
                    self.assertNotIn(b"Traceback", bad.stderr)
