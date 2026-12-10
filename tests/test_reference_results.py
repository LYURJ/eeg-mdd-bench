"""Verify the schema and scope of public benchmark tables using aggregate values."""
import csv
from pathlib import Path
import unittest


class ReferenceTablesTests(unittest.TestCase):
    def test_reference_material_is_aggregate(self):
        root = Path(__file__).resolve().parents[1] / "reference"
        tables = {"mumtaz-v0.1/metrics.csv": {"kfold"},
                  "mumtaz-loso-v0.2/metrics.csv": {"loso", "nested-loso"}}
        self.assertEqual({path.relative_to(root).as_posix() for path in root.rglob("*")
                          if path.is_file() and not path.name.startswith(".")},
                         set(tables) | {"mumtaz-loso-v0.2/README.md"})
        models = {"bandpower-svm", "riemann-lr", "eegnet"}
        metrics = {"auroc", "ci_low", "ci_high", "balanced_accuracy", "sensitivity", "specificity"}
        columns = {"protocol", "train_site", "test_site", "model", "n", "mdd", "hc"} | metrics
        for filename, protocols in tables.items():
            with self.subTest(filename=filename), (root / filename).open(newline="") as stream:
                reader = csv.DictReader(stream)
                self.assertCountEqual(reader.fieldnames, columns)
                rows = list(reader)
                self.assertCountEqual(((r["protocol"], r["model"]) for r in rows),
                                      ((p, m) for p in protocols for m in models))
                for row in rows:
                    self.assertEqual((row["train_site"], row["test_site"]), ("mumtaz", "mumtaz"))
                    self.assertEqual((row["n"], row["mdd"], row["hc"]), ("54", "28", "26"))
                    self.assertTrue(all(0 <= float(row[k]) <= 1 for k in metrics))
