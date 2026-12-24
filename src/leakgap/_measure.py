import sys

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.metrics import check_scoring
from sklearn.pipeline import Pipeline, make_pipeline

from ._pipeline import score_pipeline, take
from ._report import CODES, Report, Row, classify
from ._split import Rules, draw_split, row_ids
from ._stats import corrected_interval

NEEDS = {
    "near_duplicates": "embeddings=",
    "temporal": "time=",
    "windows": "time= and gap=",
    "groups": "groups=",
    "spatial": "coords= and radius=",
}


def _values(name, value, n):
    """Return `value` as an array with one entry per row and nothing missing."""
    if value is None:
        return None
    if name == "time":
        value = pd.Series(value)
        if isinstance(value.dtype, pd.DatetimeTZDtype):
            value = value.dt.tz_convert(None)
        value = value.to_numpy()
        if value.dtype.kind not in "iufM":
            raise ValueError("time must hold numbers or datetimes")
    value = np.asarray(value)
    if len(value) != n:
        raise ValueError(f"{name} has {len(value)} rows but X has {n}")
    if pd.isna(value).any():
        raise ValueError(f"{name} has missing values")
    if name in ("coords", "embeddings"):
        value = value.reshape(n, -1).astype(float)
    return value


def _rules(n, groups, time, gap, coords, radius, embeddings, similarity):
    if gap is not None and time is None:
        raise ValueError("gap needs time")
    if (coords is None) != (radius is None):
        raise ValueError("coords and radius must be given together")
    if radius is not None and not radius > 0:
        raise ValueError("radius must be above zero")
    time = _values("time", time, n)
    if gap is not None:
        if time.dtype.kind == "M":
            if isinstance(gap, (int, float, np.number)):
                raise ValueError("gap must be a duration such as '5D' when time holds datetimes")
            gap = pd.Timedelta(gap).to_timedelta64()
        if gap < type(gap)(0):
            raise ValueError("gap must not be negative")
    return Rules(
        groups=_values("groups", groups, n), time=time, gap=gap,
        coords=_values("coords", coords, n), radius=radius,
        embeddings=_values("embeddings", embeddings, n), similarity=similarity)


def _measured(leak, clean, leaky, splits, detail=""):
    clean, leaky = np.array(clean), np.array(leaky)
    if np.isnan(clean).any() or np.isnan(leaky).any():
        raise ValueError("scoring returned NaN")
    gap, low, high = corrected_interval(
        leaky - clean,
        np.mean([len(split.clean) for split in splits]),
        np.mean([len(split.test) for split in splits]))
    return Row(leak, detail, float(clean.mean()), float(leaky.mean()), gap, low, high,
               classify(low, high))


def measure(model, X, y, *, scoring, groups=None, time=None, gap=None, coords=None, radius=None,
            embeddings=None, similarity=0.95, leaks=None, repeats=10, random_state=None):
    """Measure how much each kind of data leakage changes a model's score.

    `model` is a scikit-learn estimator or pipeline, or a function
    `fit_predict(X_train, y_train, X_test)` that returns predictions. With a function,
    `scoring` must be a callable `(y_true, y_pred)` where higher is better.
    """
    if not (issparse(X) or hasattr(X, "iloc")):
        X = np.asarray(X)
    if issparse(X):
        X = X.tocsr()
    n = X.shape[0]
    y = np.asarray(y)
    if y.shape != (n,):
        raise ValueError(f"y must be one-dimensional with {n} rows, like X")
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    unknown = set(leaks or []) - set(CODES)
    if unknown:
        raise ValueError(f"unknown leaks: {', '.join(sorted(unknown))}. Choose from {', '.join(CODES)}")
    wanted = [leak for leak in CODES if leaks is None or leak in leaks]
    rules = _rules(n, groups, time, gap, coords, radius, embeddings, similarity)
    rng = np.random.default_rng(random_state)

    if hasattr(model, "fit"):
        pipe = model if isinstance(model, Pipeline) else make_pipeline(model)
        scorer = check_scoring(pipe, scoring=scoring)

        def score(train, test):
            return score_pipeline(pipe, X, y, train, test, scorer, rng)
    else:
        if not callable(scoring):
            raise ValueError("scoring must be a callable (y_true, y_pred) when the model is a function")

        def score(train, test):
            return float(scoring(y[test], model(take(X, train), y[train], take(X, test))))

    ids = row_ids(X)
    splits = [draw_split(ids, y, rules, rng) for _ in range(repeats)]

    # Rows for leaks that need no training; the rest are filled in below.
    rows = {}
    split_leaks = []
    for leak in wanted:
        if leak in splits[0].leaks:
            if any(len(split.leaks[leak]) for split in splits):
                split_leaks.append(leak)
            elif any(leak in split.found for split in splits):
                rows[leak] = [Row(leak, reason="every affected row also has another leak")]
            else:
                rows[leak] = [Row(leak, result="NONE FOUND")]
        elif leak in NEEDS:
            rows[leak] = [Row(leak, reason=f"pass {NEEDS[leak]}")]

    print(f"leakgap: up to {repeats * (1 + len(split_leaks))} fits", file=sys.stderr)
    clean = []
    leaky = {leak: [] for leak in split_leaks}
    for split in splits:
        clean.append(score(split.clean, split.test))
        for leak in split_leaks:
            if len(split.leaks[leak]) == 0:
                leaky[leak].append(clean[-1])
                continue
            pool = np.concatenate([split.clean, split.leaks[leak]])
            train = np.sort(rng.choice(pool, len(split.clean), replace=False))
            leaky[leak].append(score(train, split.test))
    for leak in split_leaks:
        rows[leak] = [_measured(leak, clean, leaky[leak], splits)]

    return Report([row for leak in wanted for row in rows.get(leak, [])])
