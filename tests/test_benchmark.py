import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from openpyxl import Workbook
from scipy.io import savemat
from sklearn.metrics import roc_auc_score

from eeg_mdd_bench import data, models
from eeg_mdd_bench.cli import new_output
from eeg_mdd_bench.mumtaz import CACHE_NAME, eyes_closed_rows, inventory
from eeg_mdd_bench.protocol import audit, plan
from eeg_mdd_bench.report import bootstrap_auc, tables


class ProtocolTests(unittest.TestCase):
    def test_kfold_loso_and_cross(self):
        labels = {(s, str(i)): i % 2 for s in ("A", "B") for i in range(10)}
        for method, count in (("kfold", 10), ("loso", 20), ("cross", 2), ("all", 12)):
            folds = plan(labels, method, 5, 42)
            self.assertEqual(len(folds), count)
            seen = set()
            for fold in folds:
                self.assertFalse(set(fold.train) & set(fold.test))
                self.assertEqual({labels[k] for k in fold.train}, {0, 1})
                if fold.protocol == "cross":
                    self.assertNotEqual(fold.train_site, fold.test_site)
                for key in fold.test:
                    entry = (fold.protocol, fold.train_site, key)
                    self.assertNotIn(entry, seen)
                    seen.add(entry)
            self.assertEqual(len(seen), 40 if method == "all" else 20)

    def test_leak_through_validation(self):
        rows = list(csv.DictReader(io.StringIO("fold,role,dataset,subject\n1,train,A,1\n1,test,A,2\n1,val,A,1\n")))
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit(rows)

    def test_official_inventory_rules_on_synthetic_metadata(self):
        entries = [("EC", "a"), ("EC", "b"), ("EC", "b"), ("EC", ""), ("EO", "a")]
        files = [dict(id=i, name=f"H S{900 + i} {condition}.edf", size=100,
                      computed_md5=checksum, supplied_md5="c")
                 for i, (condition, checksum) in enumerate(entries)]
        metadata = dict(id=4244171, version=2, files=files)
        self.assertEqual([r["status"] for r in eyes_closed_rows(metadata)],
                         ["include", "ambiguous_duplicate", "ambiguous_duplicate", "unverified_source_file"])
        with TemporaryDirectory() as tmp:
            (Path(tmp) / CACHE_NAME).write_text(json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, "differs from the benchmark release"):
                inventory(tmp)

    def test_copy_and_relabel(self):
        a = data.Record("A", "001", 0, Path("a"), "abc", "V")
        b = data.Record("B", "002", 1, Path("b"), "abc", "V")
        with self.assertRaisesRegex(ValueError, "Duplicate recording"):
            data.roster([a, b])
        rng = np.random.default_rng(42)
        eeg = rng.normal(size=(8, 1024))
        with patch.object(data, "load_signal", return_value=(eeg, 128)):
            with self.assertRaisesRegex(ValueError, "Duplicate decoded"):
                data.prepare([a, b])

    def test_mismatched_source_table(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            book = Workbook()
            book.active.append(["subject id", "type"])
            book.active.append([9876501, "MDD"])
            book.save(path / "subjects_information_resting.xlsx")
            with self.assertRaisesRegex(ValueError, "Missing MODMA"):
                data.index_modma(path, "uV")
            x = np.random.default_rng(4).normal(size=(129, 2000))
            savemat(path / "09876501rest synthetic.mat", {"record": x, "samplingRate": 250})
            records = data.index_modma(path, "uV")
            eeg, rate = data.load_signal(records[0])
            np.testing.assert_array_equal(eeg, x[np.array(data.EGI) - 1])
            self.assertEqual(records[0].key, ("modma", "09876501"))
            self.assertEqual(records[0].label, 1)
            self.assertEqual(data.windows(eeg, rate).shape, (2, 8, 512))
            with self.assertRaisesRegex(ValueError, "modma-unit"):
                data.index_modma(path, None)

    def test_output_failure_can_be_retried(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            with self.assertRaises(RuntimeError), new_output(out) as stage:
                (stage / "incomplete").touch()
                raise RuntimeError("interrupted")
            self.assertFalse(out.exists())
            with new_output(out) as stage:
                (stage / "ok").touch()
            with self.assertRaisesRegex(ValueError, "already exists"), new_output(out):
                pass
            self.assertTrue((out / "ok").is_file())


class ModelTests(unittest.TestCase):
    def test_target_people_do_not_change_other_predictions(self):
        import torch
        torch.set_num_threads(1)
        waves, labels = data.synthetic(9)
        train = sorted(k for k in labels if k[0] == "demo-a")
        test = sorted(k for k in labels if k[0] == "demo-b")[:3]
        y = [labels[k] for k in train]
        features = {k: models.subject_features(w) for k, w in waves.items()}
        for name in models.MODELS[:2]:
            a = models.classical(name, features, train, test, y)
            b = models.classical(name, features, train, test[:1], y)
            np.testing.assert_allclose(a[:1], b, atol=1e-7)
        a = models.neural(waves, train, test, y, 1, 13)
        b = models.neural(waves, train, test[:1], y, 1, 13)
        np.testing.assert_allclose(a[:1], b, atol=1e-7)

    def test_bootstrap_and_pairing(self):
        scores = np.array([1, 2, 2, 1, 3, 4])
        pos = np.array([[3, 4, 5], [3, 3, 4]])
        neg = np.array([[0, 1, 2], [1, 1, 2]])
        actual = bootstrap_auc(scores, pos, neg)
        for i in range(2):
            expected = roc_auc_score([1, 1, 1, 0, 0, 0], np.r_[scores[pos[i]], scores[neg[i]]])
            self.assertAlmostEqual(actual[i], expected)
        rows = [dict(protocol="cross", train_site="A", test_site="B", model=m, subject=str(i),
                     label=i % 2, score=i % 2 - 0.5) for m in models.MODELS for i in range(6)]
        summary, pairs = tables(rows, 20, 0)
        self.assertEqual(len(summary), 3)
        self.assertTrue(all(p["ci_low"] == p["ci_high"] == 0 and p["mcnemar_p_unadjusted"] == 1 for p in pairs))
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            tables(rows[:-1], 20, 0)
