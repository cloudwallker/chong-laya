import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/decision_matrix.py"


class DecisionMatrixTests(unittest.TestCase):
    def test_class_report_distinguishes_missing_and_zero_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.json"
            rows = [dict(expected=label, baseline={"choice": pred})
                    for label, pred in [("buy", "buy"), ("wait", "buy"), ("skip", None)]]
            path.write_text(json.dumps(dict(rows=rows)))
            cmd = [sys.executable, str(SCRIPT), str(path), "--class-report"]
            result = json.loads(subprocess.check_output(cmd))
            self.assertEqual(result["unavailable"], 1)
            self.assertEqual(result["classes"]["buy"]["precision"], .5)
            self.assertEqual(result["classes"]["wait"]["recall"], 0)
            self.assertIsNone(result["classes"]["wait"]["precision"])
            self.assertIsNone(result["classes"]["skip"]["f1"])
            self.assertAlmostEqual(result["macro_f1"], 1 / 3)
            path.write_text('{"rows":[]}')
            self.assertIsNone(json.loads(subprocess.check_output(cmd))["macro_f1"])

    def test_categories_exclude_unavailable_baselines_and_keep_empty_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            rows = [dict(category="need", expected="wait", baseline={"choice": "buy"}),
                    dict(category="need", expected="wait", baseline={"choice": "wait"}),
                    dict(category="need", expected="wait"), dict(category="other", expected="skip")]
            args = [sys.executable, str(SCRIPT), str(path), "--by-category"]
            path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            result = json.loads(subprocess.run(args, check=True, capture_output=True).stdout)["categories"]
            self.assertEqual(result["need"], {"scored": 2, "correct": 1, "accuracy": .5, "unavailable": 1})
            self.assertIsNone(result["other"]["accuracy"])
            rows[-1]["category"] = " "
            path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
            self.assertEqual(subprocess.run(args, capture_output=True).returncode, 2)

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

    def test_reversed_order_counts_transitions_and_incomplete_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "saved.json"

            def run(rows):
                path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
                return subprocess.run([sys.executable, str(SCRIPT), str(path), "--order-changes"],
                                      capture_output=True)

            row = {"expected": "wait", "baseline": {"choice": "skip"}}
            result = json.loads(run([{**row, "reordered": {"choice": "buy"}},
                                     {**row, "reordered": {"choice": "skip"}}, row]).stdout)
            self.assertEqual(result["baseline_by_reordered"]["skip"]["buy"], 1)
            self.assertEqual(result["comparable"], 2)
            self.assertEqual(result["changed"], 1)
            self.assertEqual(result["unavailable"], 1)
            self.assertEqual(result["change_rate"], 0.5)
            self.assertIsNone(json.loads(run([row]).stdout)["change_rate"])
            for malformed in ("", {}, [{**row, "reordered": {"choice": "unknown"}}]):
                self.assertEqual(run(malformed).returncode, 2)

    def test_paraphrase_matching_handles_shuffled_partial_and_duplicate_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "saved.json"

            def run(rows):
                path.write_text(json.dumps({"rows": rows}), encoding="utf-8")
                return subprocess.run([sys.executable, str(SCRIPT), str(path), "--paraphrase-changes"],
                                      capture_output=True)

            a = dict(pair_id="p", expected="wait", variant="original", baseline={"choice": "buy"})
            b = dict(a, variant="paraphrase", baseline={"choice": "skip"})
            rows = [b, dict(a, pair_id="x"), dict(b, pair_id="z", baseline=None),
                    a, dict(a, pair_id="z"), dict(a, pair_id="y"),
                    dict(a, pair_id="y", variant="paraphrase")]
            result = json.loads(run(rows).stdout)
            self.assertEqual(result["unavailable_pairs"], ["x", "z"])
            self.assertEqual(result["original_by_paraphrase"]["buy"]["skip"], 1)
            self.assertEqual(result["change_rate"], .5)
            self.assertEqual(result["changes"], [dict(pair_id="p", expected="wait",
                                                      original="buy", paraphrase="skip")])
            self.assertIsNone(json.loads(run([a]).stdout)["change_rate"])
            for bad in (a, dict(b, expected="skip"), dict(b, pair_id=" "), dict(b, variant="other")):
                self.assertEqual(run([a, bad]).returncode, 2)
