from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from scipy.spatial import cKDTree
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.multiclass import type_of_target

ATTEMPTS = 20


@dataclass
class Rules:
    groups: np.ndarray | None = None
    time: np.ndarray | None = None
    gap: object = None
    coords: np.ndarray | None = None
    radius: float | None = None
    embeddings: np.ndarray | None = None
    similarity: float = 0.95


@dataclass
class Split:
    test: np.ndarray
    clean: np.ndarray
    leaks: dict[str, np.ndarray]  # rows whose only problem is this leak
    found: set[str]  # leaks affecting any row, alone or with others


def row_ids(X):
    """Give identical rows the same integer. NaN equals NaN."""
    if issparse(X):
        X = X.tocsr().sorted_indices()
        bounds = zip(X.indptr[:-1], X.indptr[1:])
        keys = [X.indices[a:b].tobytes() + X.data[a:b].tobytes() for a, b in bounds]
    elif isinstance(X, pd.DataFrame):
        keys = pd.util.hash_pandas_object(X, index=False).to_numpy()
    elif X.ndim == 1:
        keys = X
    elif X.dtype == object:
        return row_ids(pd.DataFrame(X.reshape(len(X), -1)))
    else:
        keys = [row.tobytes() for row in X]
    keys = keys if isinstance(keys, np.ndarray) else np.array(keys, dtype=object)
    return pd.factorize(keys, use_na_sentinel=False)[0]


def _pick_test(ids, rules, rng, size):
    n = len(ids)
    if rules.time is None:
        candidates = np.arange(n)
    else:
        start = int(n * rng.uniform(0.4, 0.5))
        candidates = np.argsort(rules.time, kind="stable")[start:start + 2 * size]
    if rules.coords is not None:
        # One connected area: scattered test points would rule out the whole map.
        points = rules.coords[candidates]
        distance = np.linalg.norm(points - points[rng.integers(len(points))], axis=1)
        nearest = np.argsort(distance, kind="stable")
        candidates = candidates[nearest[:min(2 * size, (len(nearest) + 1) // 2)]]
    units = ids if rules.groups is None else pd.factorize(rules.groups)[0]
    shuffled = pd.Series(rng.permutation(candidates))
    members = [rows.to_numpy() for _, rows in shuffled.groupby(units[shuffled])]
    test = []
    for i in rng.permutation(len(members)):
        test.extend(members[i][:(len(members[i]) + 1) // 2])
        if len(test) >= size:
            break
    return np.sort(np.array(test))


def _affected(ids, rules, test, rest):
    """Map each leak to a mask over `rest`."""
    masks = {"exact_duplicates": np.isin(ids[rest], ids[test])}
    if rules.embeddings is not None:
        nearest = NearestNeighbors(n_neighbors=1, metric="cosine").fit(rules.embeddings[test])
        distance = nearest.kneighbors(rules.embeddings[rest])[0].ravel()
        masks["near_duplicates"] = (distance <= 1 - rules.similarity) & ~masks["exact_duplicates"]
    if rules.groups is not None:
        groups = pd.factorize(rules.groups)[0]
        masks["groups"] = np.isin(groups[rest], groups[test])
    if rules.time is not None:
        start = rules.time[test].min()
        masks["temporal"] = rules.time[rest] >= start
        if rules.gap is not None:
            masks["windows"] = (rules.time[rest] >= start - rules.gap) & ~masks["temporal"]
    if rules.coords is not None:
        distance = cKDTree(rules.coords[test]).query(rules.coords[rest])[0]
        masks["spatial"] = distance <= rules.radius
    return masks


def draw_split(ids, y, rules, rng, test_size=0.2):
    y = np.asarray(y)
    classes = type_of_target(y) in ("binary", "multiclass")
    for _ in range(ATTEMPTS):
        test = _pick_test(ids, rules, rng, max(1, int(test_size * len(ids))))
        rest = np.setdiff1d(np.arange(len(ids)), test)
        masks = _affected(ids, rules, test, rest)
        problems = np.sum(list(masks.values()), axis=0)
        clean = rest[problems == 0]
        if len(clean) < len(test):
            problem = ("too few unaffected rows are left for training. "
                       "Check groups, or use a smaller gap or radius")
        elif classes and min(len(np.unique(y[test])), len(np.unique(y[clean]))) < 2:
            problem = "the test or training rows contain only one class"
        else:
            leaks = {name: rest[mask & (problems == 1)] for name, mask in masks.items()}
            leaks["no_test_set"] = test
            found = {name for name, mask in masks.items() if mask.any()} | {"no_test_set"}
            return Split(test, clean, leaks, found)
    raise ValueError(f"No usable split after {ATTEMPTS} attempts: {problem}.")
