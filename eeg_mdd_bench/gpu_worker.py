"""Portable worker for LOSO EEGNet scores on one cohort (NumPy + PyTorch)."""
import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import platform
import time
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from . import eegnet


def source_hash():
    h = hashlib.sha256()
    for f in (Path(eegnet.__file__), Path(__file__)):
        h.update(f.read_bytes())
    return h.hexdigest()


def waveform_hash(people, waves, labels):
    h = hashlib.sha256()
    for k in people:
        a = np.ascontiguousarray(waves[k])
        h.update(json.dumps([k, int(labels[k]), a.shape, str(a.dtype)]).encode())
        h.update(a)
    return h.hexdigest()


def atomic_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, allow_nan=False)
    Path(f.name).replace(path)


def pack(args):
    from . import data

    records, _ = data.index_mumtaz(args.mumtaz)
    labels = data.roster(records)
    waves = data.prepare(records)
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez(args.out / "waves.npz", **{k[1]: a for k, a in waves.items()})
    atomic_json(args.out / "cohort.json", dict(site="mumtaz", labels={k[1]: y for k, y in labels.items()},
                                              source={r.person: r.sha256 for r in records}))


def fit(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not torch.cuda.is_available():
        raise ValueError("A visible CUDA GPU is required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.epochs < 2 or args.seed < 0:
        raise ValueError("Use at least two epochs and a nonnegative seed")
    meta = json.loads((args.bundle / "cohort.json").read_text())
    site = meta["site"]
    labels = meta["labels"]
    with np.load(args.bundle / "waves.npz", allow_pickle=False) as f:
        waves = {k: f[k] for k in f}
    people = sorted(labels)
    if set(waves) != set(people) or set(labels.values()) != {0, 1}:
        raise ValueError("The roster and the waveform subjects must match and contain both classes")
    if min(list(labels.values()).count(i) for i in (0, 1)) < 3:
        raise ValueError("Nested LOSO requires three subjects per class")
    epochs = [args.epochs // 2, args.epochs]
    recipe = dict(format=1, site=site, people=people, seed=args.seed, checkpoints=epochs,
                  wave_sha256=waveform_hash(people, waves, labels), source_sha256=source_hash(),
                  torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                  cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0))
    signature = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise ValueError("Output already exists: " + str(args.out))
    cache = args.out.with_name(args.out.name + ".parts") / signature
    cache.mkdir(parents=True, exist_ok=True)

    def run_one(indices, checkpoints):
        file = cache / ("-".join(str(i) for i in indices) + ".json")
        if file.exists():
            return json.loads(file.read_text())
        held = [people[i] for i in indices]
        train = [k for k in people if k not in held]
        scores = eegnet.neural_checkpoints(waves, train, held, [labels[k] for k in train],
                                           checkpoints, args.seed, device="cuda")
        row = dict(held=held, scores=[scores[e].tolist() for e in checkpoints])
        atomic_json(file, row)
        return row

    start = time.monotonic()
    inner = []
    pairs = list(combinations(range(len(people)), 2))
    for idx, pair in enumerate(pairs, 1):
        inner.append(run_one(pair, epochs))
        if idx % 100 == 0 or idx == len(pairs) or idx == 1:
            print("inner {}/{}  {:.1f} seconds".format(idx, len(pairs), time.monotonic()-start), flush=True)
    # Refit on each complete outer training cohort. Both predeclared epoch
    # candidates share a trajectory. The CPU selector reads only inner scores.
    outer = [run_one((i,), epochs) for i in range(len(people))]
    atomic_json(args.out, dict(recipe=recipe, inner=inner, outer=outer,
                               completed_utc=datetime.now(timezone.utc).isoformat()))
    print("Saved " + str(args.out), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    a = sub.add_parser("pack")
    a.add_argument("--mumtaz", required=True, type=Path)
    a.add_argument("--out", required=True, type=Path)
    f = sub.add_parser("fit")
    f.add_argument("--bundle", required=True, type=Path)
    f.add_argument("--out", required=True, type=Path)
    f.add_argument("--epochs", type=int, default=20)
    f.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    (pack if args.mode == "pack" else fit)(args)


if __name__ == "__main__":
    main()
