import unittest

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

from eeg_mdd_bench import data, models, nested
from eeg_mdd_bench.protocol import plan


class NestedLosoTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        waves, y = data.synthetic(17)
        self.people = tuple(sorted(k for k in waves if k[0] == "demo-a")[:6])
        self.waves = {k: waves[k] for k in self.people}
        self.features = {k: models.subject_features(self.waves[k]) for k in self.people}
        self.labels = {k: y[k] for k in self.people}
        self.grid = nested.grids(2)
        self.folds = plan(self.labels, "nested-loso", 5, 42)

    def test_cached_pair_matches_independent_fits(self):
        a, b = self.people[:2]
        _, scores = nested.fit_pair(self.people, self.waves, self.features, self.labels,
                                    self.grid, 42, (a, b))
        train = tuple(k for k in self.people if k not in (a, b))
        y = [self.labels[k] for k in train]
        for column, val in enumerate((a, b)):
            for name in ("bandpower-svm", "riemann-lr"):
                for idx, c in enumerate(self.grid[name]):
                    direct = models.classical(name, self.features, train, (val,), y, c)
                    np.testing.assert_allclose(scores[name][idx][column], direct[0], atol=1e-7)
            for idx, epoch in enumerate(self.grid["eegnet"]):
                direct = models.neural(self.waves, train, (val,), y, epoch, 42)
                np.testing.assert_allclose(scores["eegnet"][idx][column], direct[0], atol=1e-7)

    def test_selection_never_uses_outer_score_or_label(self):
        fold = self.folds[0]
        outer = fold.test[0]
        # Omitting the outer label makes accidental access an error.
        inner_labels = {k: self.labels[k] for k in fold.train}
        cache = {}
        for val in fold.train:
            pair = tuple(sorted((outer, val)))
            result = {}
            for name, grid in self.grid.items():
                result[name] = [[np.nan if k == outer else (1 if i else -1) * inner_labels[val]
                                 for k in pair] for i in range(len(grid))]
            cache[pair] = result
        best, trials, predictions, splits = nested.select(fold, cache, self.grid, inner_labels)
        for name, grid in self.grid.items():
            self.assertEqual(best[name], grid[1])
            for t in (r for r in trials if r["model"] == name):
                rows = [r for r in predictions if r["model"] == name and r["candidate"] == t["candidate"]]
                self.assertEqual(t["inner_auroc"], roc_auc_score([r["label"] for r in rows],
                                                                 [r["score"] for r in rows]))
        for row in splits:
            members = set(row["train_subjects"].split("|"))
            self.assertEqual(members, {k[1] for k in fold.train} - {row["inner_val"]})
            self.assertNotIn(outer[1], members)

    def test_small_cohort_rejected_before_inner_fit(self):
        y = {k: int(i < 2) for i, k in enumerate(self.people)}
        with self.assertRaisesRegex(ValueError, "3 subjects per class"):
            plan(y, "nested-loso", 5, 42)


class GpuHandoffTests(unittest.TestCase):
    def test_binding_to_people_waveforms_and_training_recipe(self):
        from itertools import combinations
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from eeg_mdd_bench import gpu_scores, gpu_worker
        waves, labels = data.synthetic(5)
        people = sorted(k for k in waves if k[0] == "demo-a")[:6]
        waves = {k: waves[k] for k in people}
        labels = {k: labels[k] for k in people}
        names = [k[1] for k in people]
        recipe = dict(format=1, site=people[0][0], people=names, seed=42, checkpoints=[1, 2],
                      source_sha256=gpu_worker.source_hash(), wave_sha256=gpu_worker.waveform_hash(
                          names, {k[1]: a for k, a in waves.items()}, {k[1]: y for k, y in labels.items()}))
        payload = dict(recipe=recipe, inner=[dict(held=held, scores=[[0, 1], [2, 3]])
                                             for held in combinations(names, 2)],
                       outer=[dict(held=[k], scores=[[4], [5]]) for k in names])
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture.json"
            p.write_text(json.dumps(payload))
            result = gpu_scores.load(p, waves, labels, 42, 2)
            np.testing.assert_array_equal(result.predictions(people[:2], 2), [5, 5])
            self.assertEqual(result.inner[tuple(people[:2])], [[0, 1], [2, 3]])
            with self.assertRaisesRegex(ValueError, "seed"):
                gpu_scores.load(p, waves, labels, 41, 2)
            with self.assertRaisesRegex(ValueError, "wave_sha256"):
                gpu_scores.load(p, {**waves, people[0]: -waves[people[0]]}, labels, 42, 2)
            payload["inner"].pop()
            p.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "Incomplete GPU"):
                gpu_scores.load(p, waves, labels, 42, 2)

    def test_assembled_scores_match_direct_nested_evaluation(self):
        from argparse import Namespace
        from itertools import combinations
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from eeg_mdd_bench import cli, gpu_worker
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        all_waves, all_labels = data.synthetic(42)
        people = sorted(k for k in all_waves if k[0] == "demo-a")[:6]
        waves = {k: all_waves[k] for k in people}
        labels = {k: all_labels[k] for k in people}
        names = [k[1] for k in people]
        recipe = dict(format=1, site="demo-a", people=names, seed=42, checkpoints=[1, 2],
                      source_sha256=gpu_worker.source_hash(), wave_sha256=gpu_worker.waveform_hash(
                          names, {k[1]: a for k, a in waves.items()}, {k[1]: y for k, y in labels.items()}))

        def part(held):
            train = [k for k in people if k not in held]
            scores = models.neural_checkpoints(waves, train, held, [labels[k] for k in train], (1, 2), 42)
            return dict(held=[k[1] for k in held], scores=[scores[e].tolist() for e in (1, 2)])

        with TemporaryDirectory() as tmp, patch.object(data, "synthetic", return_value=(waves, labels)), patch("builtins.print"):
            root = Path(tmp)
            fixture = root / "cpu_emulation_of_gpu_handoff.json"
            fixture.write_text(json.dumps(dict(recipe=recipe, inner=[part(k) for k in combinations(people, 2)],
                                               outer=[part((k,)) for k in people])))
            for method in ("loso", "nested-loso"):
                outputs = []
                for flag in (None, fixture):
                    dest = root / (method + ("-direct" if flag is None else "-assembled"))
                    cli.run(Namespace(command="demo", epochs=2, bootstrap=20, seed=42, protocol=method,
                                      folds=5, out=dest, threads=1, workers=1, gpu_scores=flag))
                    outputs.append(dest)
                for name in (["predictions.csv", "metrics.csv"] +
                             (["inner_predictions.csv", "inner_selection.csv"] if method == "nested-loso" else [])):
                    self.assertEqual((outputs[0] / name).read_text(), (outputs[1] / name).read_text())
