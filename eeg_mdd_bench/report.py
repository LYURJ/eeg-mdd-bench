"""Recompute subject-level results from held-out decision scores."""
import csv
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import binomtest, rankdata
from sklearn.metrics import roc_auc_score

from .models import MODELS


def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def grouped_predictions(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        group = tuple(row[k] for k in ("protocol", "train_site", "test_site"))
        model, person = row["model"], row["subject"]
        store = groups[group][model]
        label, score = int(row["label"]), float(row["score"])
        if person in store or label not in (0, 1) or not np.isfinite(score):
            raise ValueError(f"Invalid or repeated subject prediction for {group}, {model}, {person}")
        store[person] = (label, score)
    if not groups:
        raise ValueError("No predictions")
    return groups


def bootstrap_auc(scores, pos, neg):
    sample = np.concatenate([scores[pos], scores[neg]], axis=1)
    n = pos.shape[1]
    ranks = rankdata(sample, axis=1)
    return (ranks[:, :n].sum(1) - n * (n + 1) / 2) / (n * neg.shape[1])


def tables(rows, repeats, seed):
    summary, comparisons = [], []
    for group, models in grouped_predictions(rows).items():
        if set(models) != set(MODELS):
            raise ValueError(f"Expected predictions from all three baselines: {group}")
        context = dict(zip(("protocol", "train_site", "test_site"), group))
        reference = models[MODELS[0]]
        people = sorted(reference)
        y = np.array([reference[k][0] for k in people])
        neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        if not len(pos) or not len(neg):
            raise ValueError(f"AUROC requires both classes: {group}")
        rng = np.random.default_rng(seed)
        ip = rng.choice(pos, size=(repeats, len(pos)))
        iq = rng.choice(neg, size=(repeats, len(neg)))
        aucs, simulated, correct = {}, {}, {}
        for model in MODELS:
            by_person = models[model]
            if set(by_person) != set(people) or any(by_person[k][0] != reference[k][0] for k in people):
                raise ValueError(f"Unpaired model predictions in {group}")
            scores = np.array([by_person[k][1] for k in people])
            correct[model] = (scores >= 0) == y
            sensitivity, specificity = correct[model][pos].mean(), correct[model][neg].mean()
            aucs[model] = roc_auc_score(y, scores)
            simulated[model] = bootstrap_auc(scores, ip, iq)
            lo, hi = np.quantile(simulated[model], [0.025, 0.975])
            summary.append(dict(**context, model=model, n=len(y), mdd=len(pos), hc=len(neg),
                                auroc=aucs[model], ci_low=lo, ci_high=hi,
                                balanced_accuracy=(sensitivity + specificity) / 2,
                                sensitivity=sensitivity, specificity=specificity))
        if group[0] == "cross":
            for a, b in combinations(MODELS, 2):
                lo, hi = np.quantile(simulated[a] - simulated[b], [0.025, 0.975])
                wins = int((correct[a] & ~correct[b]).sum())
                losses = int((correct[b] & ~correct[a]).sum())
                p = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.
                comparisons.append(dict(**context, model_a=a, model_b=b, delta_auc=aucs[a] - aucs[b],
                                        ci_low=lo, ci_high=hi, only_a_correct=wins, only_b_correct=losses,
                                        mcnemar_p_unadjusted=p))
    return summary, comparisons


def report(out, rows, repeats, seed):
    summary, paired = tables(rows, repeats, seed)
    write_csv(out / "metrics.csv", summary)
    if paired:
        write_csv(out / "paired_comparisons.csv", paired)
    lines = [r"\begin{tabular}{lllrrr}", r"Protocol & Train / Test & Model & $N$ & AUROC [95\% CI] & BA \\", r"\hline"]
    for row in summary:
        lines.append(("{protocol} & {train_site} / {test_site} & {model} & {n} & "
                      "{auroc:.3f} [{ci_low:.3f}, {ci_high:.3f}] & {balanced_accuracy:.3f} ").format(**row)
                     + r"\\")
    (out / "table.tex").write_text("\n".join(lines + [r"\end{tabular}"]) + "\n", encoding="utf-8")
