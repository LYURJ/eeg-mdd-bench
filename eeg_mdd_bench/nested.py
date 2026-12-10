"""Exact nested leave-one-person-out evaluation, with resumable inner fits."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
from itertools import combinations
import json
from multiprocessing import get_context
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
import torch

from . import eegnet, models

C_GRID = (0.1, 1., 10.)


def grids(epochs):
    if epochs < 2:
        raise ValueError("Nested LOSO needs at least two EEGNet epoch candidates")
    return {"bandpower-svm": C_GRID, "riemann-lr": C_GRID, "eegnet": (epochs // 2, epochs)}


def inner_train(people, first, second):
    return tuple(k for k in people if k != first and k != second)


def fit_pair(people, waves, features, labels, candidates, seed, pair, eeg_scores=None):
    # A fit excluding A and B is identical for outer A / inner B and the reverse.
    # Predict both independently; the selector for outer A receives only B's score.
    a, b = pair
    train = inner_train(people, a, b)
    y = [labels[k] for k in train]
    scores = {}
    for name in ("bandpower-svm", "riemann-lr"):
        scores[name] = [models.classical(name, features, train, pair, y, c).tolist()
                        for c in candidates[name]]
    if eeg_scores is None:
        nn = models.neural_checkpoints(waves, train, pair, y, candidates["eegnet"], seed)
        eeg_scores = [nn[e].tolist() for e in candidates["eegnet"]]
    scores["eegnet"] = eeg_scores
    return pair, scores


# Spawn workers receive the data once. Each fit starts from the same fixed seed.
def _start_worker(people, waves, features, labels, candidates, seed, threads):
    global _worker_inputs
    _worker_inputs = (people, waves, features, labels, candidates, seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def _work(pair):
    with threadpool_limits(limits=1, user_api="blas"):
        return fit_pair(*_worker_inputs, pair)


def fingerprint(people, waves, labels, candidates, seed, threads):
    h = sha256()
    provenance = [seed, threads, candidates, platform.platform(), platform.python_version(),
                  {p: version(p) for p in ("numpy", "scipy", "pyriemann", "scikit-learn", "torch")}]
    h.update(json.dumps(provenance, sort_keys=True).encode())
    for path in (Path(__file__), Path(models.__file__), Path(eegnet.__file__)):
        h.update(path.read_bytes())
    for person in people:
        array = np.ascontiguousarray(waves[person])
        h.update(json.dumps([person, labels[person], array.shape, str(array.dtype)]).encode())
        h.update(array)
    return h.hexdigest()


def inner_results(people, waves, features, labels, candidates, seed, threads, workers, cache, gpu=None):
    if gpu is not None:
        with threadpool_limits(limits=1, user_api="blas"):
            return dict(fit_pair(people, waves, features, labels, candidates, seed, pair, gpu.inner[pair])
                        for pair in combinations(people, 2))
    stamp = fingerprint(people, waves, labels, candidates, seed, threads)
    directory = cache / stamp
    directory.mkdir(parents=True, exist_ok=True)
    pairs = list(combinations(people, 2))
    locations = {pair: directory / f"{i:05d}.json" for i, pair in enumerate(pairs)}
    found, todo = {}, []
    for pair, path in locations.items():
        if path.exists():
            entry = json.loads(path.read_text())
            if entry["pair"] != [list(k) for k in pair] or entry["fingerprint"] != stamp:
                raise ValueError(f"Invalid nested cache entry: {path}")
            found[pair] = entry["scores"]
        else:
            todo.append(pair)
    print(f"Nested {people[0][0]}: {len(found)} / {len(pairs)} inner fits cached", flush=True)
    if not todo:
        return found
    init = (people, waves, features, labels, candidates, seed, threads)

    def collect(completed):
        for pair, values in completed:
            with NamedTemporaryFile(mode="w", dir=directory, suffix=".tmp", delete=False) as stream:
                json.dump(dict(pair=pair, fingerprint=stamp, scores=values), stream, allow_nan=False)
            Path(stream.name).replace(locations[pair])
            found[pair] = values
            if len(found) % 25 == 0 or len(found) == len(pairs):
                print(f"Nested {people[0][0]}: {len(found)} / {len(pairs)} inner fits", flush=True)
    if workers == 1:
        _start_worker(*init)
        collect(map(_work, todo))
    else:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn"),
                                 initializer=_start_worker, initargs=init) as pool:
            collect(pool.map(_work, todo, chunksize=1))
    return found


def select(fold, scores_by_pair, candidates, labels):
    outer = fold.test[0]
    y = [labels[k] for k in fold.train]
    winners, trials, predictions, splits = {}, [], [], []
    matrices = {m: [] for m in candidates}
    for val in fold.train:
        pair = tuple(sorted((outer, val)))
        column = pair.index(val)
        subset = tuple(k for k in fold.train if k != val)
        splits.append(dict(dataset=val[0], outer_fold=fold.fold, outer_test=outer[1],
                           inner_val=val[1], train_n=len(subset),
                           train_subjects="|".join(k[1] for k in subset)))
        for m, grid in candidates.items():
            values = [v[column] for v in scores_by_pair[pair][m]]
            matrices[m].append(values)
            for candidate, score in zip(grid, values, strict=True):
                predictions.append(dict(dataset=val[0], outer_fold=fold.fold, outer_test=outer[1],
                                        inner_val=val[1], model=m, candidate=candidate,
                                        label=labels[val], score=score))
    for m, grid in candidates.items():
        aucs = [roc_auc_score(y, scores) for scores in np.array(matrices[m]).T]
        # AUROC is a U statistic. Compare its integer double-U numerator so
        # numerical differences in trapezoidal integration cannot break a tie.
        positives = sum(y)
        doubled_u = np.rint(np.array(aucs) * 2 * positives * (len(y) - positives))
        best = int(np.argmax(doubled_u))
        winners[m] = grid[best]
        for idx, (value, auc) in enumerate(zip(grid, aucs, strict=True)):
            trials.append(dict(dataset=outer[0], outer_fold=fold.fold, outer_test=outer[1],
                               model=m, parameter="epochs" if m == "eegnet" else "C",
                               candidate=value, inner_auroc=auc, selected=int(idx == best)))
    return winners, trials, predictions, splits
