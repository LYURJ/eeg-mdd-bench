"""Evaluation folds contain whole people, including all their sessions."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import permutations

from sklearn.model_selection import LeaveOneOut, StratifiedKFold


@dataclass(frozen=True)
class Fold:
    protocol: str
    train_site: str
    test_site: str
    fold: int
    train: tuple
    test: tuple

    def rows(self):
        for role, keys in (("train", self.train), ("test", self.test)):
            for dataset, subject in keys:
                yield dict(protocol=self.protocol, train_site=self.train_site, test_site=self.test_site,
                           fold=self.fold, role=role, dataset=dataset, subject=subject)


def audit(rows):
    """Check subject assignments in each experiment/fold; tolerate repeated window rows."""
    assignments, roles = {}, defaultdict(set)
    for row in rows:
        for field in ("fold", "role", "dataset", "subject"):
            if not str(row.get(field, "") or "").strip() and row.get(field) != 0:
                raise ValueError(f"Split row missing {field}")
        group = tuple(str(row.get(k, "")).strip() for k in ("protocol", "train_site", "test_site", "fold"))
        role = row["role"].strip()
        if role not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split role: {role!r}")
        person = (row["dataset"].strip(), row["subject"].strip())
        key = group, person
        if key in assignments and assignments[key] != role:
            raise ValueError(f"Subject overlap in {group}: {person} in {assignments[key]} and {role}")
        assignments[key] = role
        roles[group].add(role)
    if not roles or any(not {"train", "test"} <= present for present in roles.values()):
        raise ValueError("Every fold must have train and test rows")
    return len(roles)


def plan(labels, protocol, folds, seed):
    sites = sorted({k[0] for k in labels})
    people = {s: sorted(k for k in labels if k[0] == s) for s in sites}
    for site, keys in people.items():
        ys = [labels[k] for k in keys]
        if set(ys) != {0, 1}:
            raise ValueError(f"{site} must have both MDD and HC")
    result = []
    if protocol in {"kfold", "loso", "nested-loso", "all"}:
        method = "kfold" if protocol == "all" else protocol
        for site, keys in people.items():
            ys = [labels[k] for k in keys]
            if method == "kfold":
                if folds < 2 or min(ys.count(0), ys.count(1)) < folds:
                    raise ValueError(f"{site} requires at least {folds} subjects per class for {folds}-fold CV")
                splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
            else:
                minimum = 3 if method == "nested-loso" else 2
                if min(ys.count(0), ys.count(1)) < minimum:
                    raise ValueError(f"{site} requires {minimum} subjects per class for {method}")
                splitter = LeaveOneOut()
            for number, (a, b) in enumerate(splitter.split(keys, ys), 1):
                result.append(Fold(method, site, site, number, tuple(keys[i] for i in a),
                                   tuple(keys[i] for i in b)))
    if protocol in {"cross", "all"}:
        if len(sites) < 2:
            raise ValueError("Cross-dataset evaluation requires both cohorts")
        for source, target in permutations(sites, 2):
            result.append(Fold("cross", source, target, 1, tuple(people[source]), tuple(people[target])))
    audit(row for fold in result for row in fold.rows())
    return result
