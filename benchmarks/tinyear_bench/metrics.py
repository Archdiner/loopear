"""Trial metrics and recording-grouped bootstrap intervals."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, target: float) -> dict[str, float] | None:
    """Highest recall whose false-positive rate on these scores does not exceed the target."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    positive = s[y == 1]
    negative = s[y == 0]
    if positive.size == 0 or negative.size == 0:
        return None
    recall = 0.0
    fpr = 0.0
    threshold = float(np.max(s)) + 1.0
    for candidate in np.sort(np.unique(s))[::-1]:
        rate = float(np.mean(negative >= candidate))
        if rate > target + 1e-12:
            break
        recall = float(np.mean(positive >= candidate))
        fpr = rate
        threshold = float(candidate)
    return {"recall": recall, "fpr": fpr, "threshold": threshold}


def partial_auc(y_true: np.ndarray, scores: np.ndarray, max_fpr: float = 0.1) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    try:
        return float(roc_auc_score(y, s, max_fpr=max_fpr))
    except ValueError:
        return None


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return None
    return float(average_precision_score(y, s))


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, bins: int = 10) -> float | None:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    if y.size == 0 or y.shape != p.shape:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for index in range(bins):
        if index == bins - 1:
            mask = (p >= edges[index]) & (p <= edges[index + 1])
        else:
            mask = (p >= edges[index]) & (p < edges[index + 1])
        count = int(mask.sum())
        if count == 0:
            continue
        total += (count / float(y.size)) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(total)


def _bundle(records: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    y = np.concatenate([np.asarray(row["y"], dtype=np.int64).reshape(-1) for row in records])
    s = np.concatenate([np.asarray(row[key], dtype=np.float64).reshape(-1) for row in records])
    return y, s


def metric_value(records: list[dict], key: str, name: str) -> float | None:
    if not records:
        return None
    y, scores = _bundle(records, key)
    if name == "r_at_fpr5":
        found = recall_at_fpr(y, scores, 0.05)
        return None if found is None else found["recall"]
    if name == "r_at_fpr1":
        found = recall_at_fpr(y, scores, 0.01)
        return None if found is None else found["recall"]
    if name == "pauc":
        return partial_auc(y, scores, 0.1)
    if name == "auroc":
        if np.unique(y).size < 2:
            return None
        try:
            return float(roc_auc_score(y, scores))
        except ValueError:
            return None
    if name == "ap":
        return average_precision(y, scores)
    raise ValueError(name)


def group_bootstrap(
    records: list[dict],
    key: str,
    name: str,
    n_resamples: int,
    seed: int,
) -> dict[str, float | int | None]:
    point = metric_value(records, key, name)
    groups = sorted({str(row["group"]) for row in records})
    by_group: dict[str, list[dict]] = {group: [] for group in groups}
    for row in records:
        by_group[str(row["group"])].append(row)
    if len(groups) < 2 or point is None:
        return {"point": point, "low": None, "high": None, "n": 0}
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(groups), size=(n_resamples, len(groups)))
    samples: list[float] = []
    for draw in drawn:
        bag: list[dict] = []
        for index in draw:
            bag.extend(by_group[groups[int(index)]])
        value = metric_value(bag, key, name)
        if value is not None and np.isfinite(value):
            samples.append(float(value))
    if not samples:
        return {"point": point, "low": None, "high": None, "n": 0}
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"point": point, "low": float(low), "high": float(high), "n": len(samples)}


def paired_difference(
    records: list[dict],
    key_a: str,
    key_b: str,
    name: str,
    n_resamples: int,
    seed: int,
) -> dict[str, float | int | None]:
    point_a = metric_value(records, key_a, name)
    point_b = metric_value(records, key_b, name)
    if point_a is None or point_b is None:
        return {"point": None, "low": None, "high": None, "n": 0, "pass": False}
    groups = sorted({str(row["group"]) for row in records})
    by_group: dict[str, list[dict]] = {group: [] for group in groups}
    for row in records:
        by_group[str(row["group"])].append(row)
    point = float(point_a - point_b)
    if len(groups) < 2:
        return {"point": point, "low": None, "high": None, "n": 0, "pass": False}
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, len(groups), size=(n_resamples, len(groups)))
    samples: list[float] = []
    for draw in drawn:
        bag: list[dict] = []
        for index in draw:
            bag.extend(by_group[groups[int(index)]])
        left = metric_value(bag, key_a, name)
        right = metric_value(bag, key_b, name)
        if left is None or right is None:
            continue
        if np.isfinite(left) and np.isfinite(right):
            samples.append(float(left - right))
    if not samples:
        return {"point": point, "low": None, "high": None, "n": 0, "pass": False}
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "point": point,
        "low": float(low),
        "high": float(high),
        "n": len(samples),
        "pass": bool(low > 0.0),
    }


def fit_linear_probe(features: np.ndarray, labels: np.ndarray):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or len(x) < 4 or np.unique(y).size < 2:
        return None
    mu = x.mean(axis=0)
    sd = np.clip(x.std(axis=0), 1e-6, None)
    clf = LogisticRegression(max_iter=400, class_weight="balanced")
    clf.fit((x - mu) / sd, y)
    return mu, sd, clf


def apply_linear_probe(bundle, features: np.ndarray) -> np.ndarray:
    mu, sd, clf = bundle
    x = (np.asarray(features, dtype=np.float64) - mu) / sd
    probs = clf.predict_proba(x)
    # Binary probes expose the positive-class column. Count probes keep every class.
    if probs.shape[1] == 2:
        return probs[:, 1]
    return probs


def fit_knn(features: np.ndarray, labels: np.ndarray, k: int = 5):
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    if x.ndim != 2 or len(x) < 4 or np.unique(y).size < 2:
        return None
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.clip(norm, 1e-8, None)
    neighbors = min(k, len(x))
    clf = KNeighborsClassifier(n_neighbors=neighbors, metric="euclidean", weights="uniform")
    clf.fit(x, y)
    return clf


def apply_knn(clf, features: np.ndarray) -> np.ndarray:
    x = np.asarray(features, dtype=np.float64)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.clip(norm, 1e-8, None)
    probs = clf.predict_proba(x)
    if probs.shape[1] == 2:
        classes = list(clf.classes_)
        return probs[:, classes.index(1)] if 1 in classes else probs[:, -1]
    return probs
