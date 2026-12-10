"""Validate portable GPU results before assembling subject-level tables."""
from dataclasses import dataclass
from itertools import combinations
import json

import numpy as np

from .gpu_worker import source_hash, waveform_hash


@dataclass
class GpuScores:
    recipe: dict
    inner: dict
    outer: dict

    def predictions(self, keys, epoch):
        index = self.recipe["checkpoints"].index(epoch)
        return np.array([self.outer[k][index] for k in keys])


def load(path, waves, labels, seed, epochs):
    payload = json.loads(path.read_text())
    recipe = payload["recipe"]
    people = tuple(sorted(labels))
    sites = {k[0] for k in people}
    if len(sites) != 1 or sites != {recipe["site"]}:
        raise ValueError("GPU scores must come from exactly the requested cohort")
    keys = [k[1] for k in people]
    expected = dict(format=1, people=keys, seed=seed, checkpoints=[epochs // 2, epochs],
                    source_sha256=source_hash(),
                    wave_sha256=waveform_hash(keys, {k[1]: waves[k] for k in people},
                                              {k[1]: labels[k] for k in people}))
    for field, value in expected.items():
        if recipe.get(field) != value:
            raise ValueError(f"GPU score mismatch: {field}")

    def read_parts(name, count):
        parts = {}
        for row in payload[name]:
            held = tuple((recipe["site"], person) for person in row["held"])
            scores = np.asarray(row["scores"], dtype=float)
            if held in parts or scores.shape != (2, count) or not np.isfinite(scores).all():
                raise ValueError(f"Invalid GPU predictions for {held}")
            parts[held] = scores.tolist()
        if set(parts) != set(combinations(people, count)):
            raise ValueError(f"Incomplete GPU predictions: {name}")
        return parts

    inner = read_parts("inner", 2)
    outer = {k[0]: [a[0] for a in scores] for k, scores in read_parts("outer", 1).items()}
    return GpuScores(recipe, inner, outer)
