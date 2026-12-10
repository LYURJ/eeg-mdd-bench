"""Command-line entry points."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from urllib.error import URLError

from . import __version__
from .mumtaz import fetch


@contextmanager
def new_output(path):
    """Publish a complete run in one rename; refuse to overwrite a prior run."""
    path = path.absolute()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise ValueError(f"Output already exists: {path}. Choose a new --out directory.")
    with TemporaryDirectory(dir=path.parent, prefix=".eeg-run-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        yield stage
        os.rename(stage, path)


def run(args):
    import numpy as np
    import torch
    from . import data, models
    from . import nested
    from .protocol import plan
    from .report import report, write_csv

    records = []
    ledger = []
    demo = args.command == "demo"
    if args.epochs < 1 or args.bootstrap < 1 or args.seed < 0:
        raise ValueError("epochs and bootstrap must be positive; seed must be nonnegative")
    if demo:
        waves, labels = data.synthetic(args.seed)
    else:
        if args.mumtaz:
            mumtaz, ledger = data.index_mumtaz(args.mumtaz)
            records.extend(mumtaz)
        if args.modma:
            records.extend(data.index_modma(args.modma, args.modma_unit))
        if not records:
            raise ValueError("Specify --mumtaz and/or --modma for real data")
        labels = data.roster(records)
    folds = plan(labels, args.protocol, args.folds, args.seed)
    with new_output(args.out) as out:
        write_csv(out / "splits.csv", [row for fold in folds for row in fold.rows()])
        if not demo:
            if ledger:
                write_csv(out / "mumtaz_cohort.csv", ledger)
            waves = data.prepare(records)
            write_csv(out / "recordings.csv", [
                dict(dataset=r.dataset, subject=r.person, label=r.label, file=r.path.name,
                     sha256=r.sha256, input_unit=r.unit) for r in records])
        features = {key: models.subject_features(w) for key, w in waves.items()}
        gpu = None
        if args.gpu_scores:
            from .gpu_scores import load
            if args.protocol not in ("loso", "nested-loso"):
                raise ValueError("--gpu-scores supports LOSO and nested LOSO")
            gpu = load(args.gpu_scores, waves, labels, args.seed, args.epochs)
        torch.set_num_threads(args.threads)
        torch.use_deterministic_algorithms(True)
        predictions = []
        nested_run = args.protocol == "nested-loso"
        inner_scores, trials, validation, inner_splits = {}, [], [], []
        if nested_run:
            candidates = nested.grids(args.epochs)
            cache = args.out.with_name(args.out.name + ".inner-cache")
            for site in sorted({k[0] for k in labels}):
                people = tuple(sorted(k for k in labels if k[0] == site))
                inner_scores.update(nested.inner_results(
                    people, {k: waves[k] for k in people}, {k: features[k] for k in people},
                    {k: labels[k] for k in people}, candidates, args.seed, args.threads,
                    args.workers, cache, gpu=gpu))
        for fold in folds:
            y = np.array([labels[k] for k in fold.train])
            print(f"{fold.protocol} {fold.train_site} -> {fold.test_site}, fold {fold.fold}", flush=True)
            selected = {"bandpower-svm": 1., "riemann-lr": 1., "eegnet": args.epochs}
            if nested_run:
                selected, rows, scores, assignments = nested.select(fold, inner_scores, candidates, labels)
                trials.extend(rows)
                validation.extend(scores)
                inner_splits.extend(assignments)
            for name in models.MODELS:
                if name == "eegnet" and gpu is not None:
                    scores = gpu.predictions(fold.test, selected[name])
                elif name == "eegnet":
                    scores = models.neural(waves, fold.train, fold.test, y, selected[name], args.seed)
                else:
                    scores = models.classical(name, features, fold.train, fold.test, y, selected[name])
                for key, score in zip(fold.test, scores, strict=True):
                    predictions.append(dict(protocol=fold.protocol, train_site=fold.train_site,
                                            test_site=fold.test_site, fold=fold.fold, subject=key[1],
                                            model=name, label=labels[key], windows=len(waves[key]),
                                            score=float(score), predicted=int(score >= 0)))
        write_csv(out / "predictions.csv", predictions)
        if nested_run:
            write_csv(out / "inner_selection.csv", trials)
            write_csv(out / "inner_predictions.csv", validation)
            write_csv(out / "inner_splits.csv", inner_splits)
        report(out, predictions, args.bootstrap, args.seed)
        source_hash = hashlib.sha256()
        sources = Path(__file__).parent
        for path in sorted(sources.glob("*.py")):
            source_hash.update(path.name.encode())
            source_hash.update(path.read_bytes())
        info = dict(protocol_version=__version__, synthetic=demo, seed=args.seed, protocol=args.protocol,
                    folds=args.folds if args.protocol in ("all", "kfold") else None,
                    bootstrap=args.bootstrap, epochs=args.epochs, threads=args.threads, device="cpu",
                    rate_hz=data.RATE, seconds=data.SECONDS, channels=data.CHANNELS, egi_channels=data.EGI,
                    eegnet_windows_per_person_per_epoch=models.WINDOWS_PER_EPOCH, bands_hz=models.BANDS,
                    people=dict(Counter(k[0] for k in labels)), source_sha256=source_hash.hexdigest(),
                    python=platform.python_version(), platform=platform.platform(),
                    packages={p: version(p) for p in ("torch", "pyriemann", "numpy", "scipy",
                                                       "scikit-learn", "mne", "openpyxl")})
        if nested_run:
            info.update(inner_protocol="loso", candidate_grid=candidates, workers=args.workers,
                        selection_metric="pooled inner subject AUROC", tie_break="smallest candidate",
                        inner_splits=len(inner_splits), unique_inner_fits_per_candidate=len(inner_scores))
        if gpu is not None:
            from .mumtaz import digest
            info.update(device="CPU (classical), CUDA (EEGNet)", eegnet_backend=gpu.recipe,
                        gpu_scores_sha256=digest(args.gpu_scores))
        (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"Saved {args.out}")


def main():
    parser = argparse.ArgumentParser(prog="eeg-mdd-bench", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("fetch-mumtaz", help="Download and verify official Figshare v2 eyes-closed EDFs")
    download.add_argument("--out", type=Path, required=True)
    for command in ("run", "demo"):
        p = sub.add_parser(command, help="Evaluate real EEG" if command == "run" else "Run two synthetic cohorts")
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--protocol", choices=("kfold", "loso", "nested-loso", "cross", "all"), default="all" if command == "demo" else "kfold")
        p.add_argument("--folds", type=int, default=5)
        p.add_argument("--epochs", type=int, default=2 if command == "demo" else 20)
        p.add_argument("--bootstrap", type=int, default=2000)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--workers", type=int, default=1, help="Parallel inner fits for nested LOSO")
        p.add_argument("--gpu-scores", type=Path, help="EEGNet LOSO scores from this version of gpu_worker")
        if command == "run":
            p.add_argument("--mumtaz", type=Path, help="Original Figshare EDF directory")
            p.add_argument("--modma", type=Path, help="Original 128-channel resting MAT + XLSX directory")
            p.add_argument("--modma-unit", choices=("uV", "V"), help="Amplitude unit in your MODMA MAT export")
    check = sub.add_parser("audit", help="Check a split CSV for subject overlap")
    check.add_argument("splits", type=Path)
    rebuild = sub.add_parser("report", help="Regenerate metric tables from subject predictions")
    rebuild.add_argument("predictions", type=Path)
    rebuild.add_argument("--out", type=Path, required=True)
    rebuild.add_argument("--bootstrap", type=int, default=2000)
    rebuild.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "fetch-mumtaz":
            print(f"Verified {fetch(args.out)} eyes-closed EDF files.")
        elif args.command == "audit":
            from .protocol import audit
            from .report import read_csv
            print(f"Passed subject-overlap check for {audit(read_csv(args.splits))} folds.")
        elif args.command == "report":
            from .report import read_csv, report
            if args.bootstrap < 1 or args.seed < 0:
                raise ValueError("bootstrap must be positive and seed nonnegative")
            with new_output(args.out) as out:
                report(out, read_csv(args.predictions), args.bootstrap, args.seed)
        else:
            if args.threads < 1 or args.workers < 1:
                raise ValueError("threads and workers must be positive")
            run(args)
    except (ValueError, OSError, URLError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
