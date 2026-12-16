"""Lightweight tests; no model training or ML dependencies required."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "run_experiment.py"
ARCHIVE = ROOT / "warehouse_review_results" / "recorded_colab"

class ProjectTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args],
                              capture_output=True, text=True, cwd=ROOT)

    def test_syntax_and_notebook_order(self):
        script = SCRIPT.read_text(encoding="utf-8")
        ast.parse(script)
        notebook = json.loads((ROOT / "M508C_Big_Data_Analytics.ipynb").read_text(encoding="utf-8"))
        sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
        for code in sources:
            ast.parse(code)
        self.assertEqual(sum("def timed_cpu_predictions(" in code for code in sources), 1)
        evaluation = next(i for i, code in enumerate(sources) if "def timed_cpu_predictions(" in code)
        calibration = next(i for i, code in enumerate(sources) if "def heldout_probabilities(" in code)
        resources = next(i for i, code in enumerate(sources) if "resource_rows = []" in code)
        self.assertLess(evaluation, calibration)
        self.assertLess(calibration, resources)
        self.assertIn("random_seed = 100", script)
        self.assertNotIn("from google.colab", script)

    def test_help(self):
        result = self.run_cli("--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--check-data", result.stdout)

    def test_data_checks(self):
        with tempfile.TemporaryDirectory() as work:
            valid = Path(work) / "valid.csv"
            valid.write_text("instruction,intent,category,tags,response\nplease track order,track_order,ORDER,test,response\n", encoding="utf-8")
            result = self.run_cli("--data", str(valid), "--check-data")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("1 rows", result.stdout)
            invalid = Path(work) / "invalid.csv"
            invalid.write_text("instruction,intent\nhelp,track_order\n", encoding="utf-8")
            result = self.run_cli("--data", str(invalid), "--check-data")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Missing required columns", result.stderr)
            result = self.run_cli("--data", str(Path(work) / "missing.csv"), "--check-data")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Dataset not found", result.stderr)

    def test_archived_metrics(self):
        with (ARCHIVE / "test_metrics_displayed.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 12)
        for row in rows:
            expected = 1 - int(row["Errors"]) / 1723
            self.assertAlmostEqual(expected, float(row["Accuracy"]), places=4)
        cnn = next(row for row in rows if row["Model"] == "CNN")
        self.assertEqual(float(cnn["Macro F1"]), 0.9881)
        self.assertEqual(float(cnn["CPU ms/request"]), 0.0402)

    def test_archived_figures(self):
        with (ARCHIVE / "figure_manifest.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 49)
        for row in rows:
            data = (ARCHIVE / "figures" / row["Filename"]).read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["SHA-256"])

if __name__ == "__main__":
    unittest.main()
