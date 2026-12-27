import sys

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.metrics import check_scoring
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline, make_pipeline

from ._pipeline import SparseResampling, leaky_steps, score_pipeline, take
from ._report import CODES, Report, Row, classify
from ._split import NoSplit, Rules, class_codes, draw_leaky, draw_split, row_ids
from ._stats import corrected_interval

PIPELINE_LEAKS = ("preprocessing", "resampling", "selection")
INNER_SPLITS = 3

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
    if not 0 < similarity <= 1:
        raise ValueError("similarity must be above 0 and at most 1")
    time = _values("time", time, n)
    if gap is not None:
        zero = 0
        # NumPy counts timedelta64 as a number
        number = isinstance(gap, (int, float, np.number)) and not isinstance(gap, np.timedelta64)
        if time.dtype.kind == "M":
            if number:
                raise ValueError("gap must be a duration such as '5D' when time holds datetimes")
            gap = pd.Timedelta(gap).to_timedelta64()
            zero = np.timedelta64(0, "ns")
        elif not number:
            raise ValueError("gap must be a number when time holds numbers")
        if gap < zero:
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


def _suspect_columns(X, suspect):
    """Check `suspect` and return the columns as a list."""
    suspect = [suspect] if isinstance(suspect, (str, int)) else list(suspect)
    if issparse(X) or len(X.shape) != 2:
        raise ValueError("suspect needs X to be a table")
    known = X.columns if hasattr(X, "iloc") else range(X.shape[1])
    unknown = [column for column in suspect if column not in known]
    if unknown or not suspect:
        raise ValueError(f"suspect columns not found in X: {unknown}")
    return suspect


def _shuffle_columns(X, columns, split, rng):
    """Shuffle `columns` together, separately within training and test rows."""
    order = np.arange(len(X))
    for rows in (split.clean, split.test):
        order[rows] = rng.permutation(rows)
    X = X.copy()
    for column in columns:
        if hasattr(X, "iloc"):
            X[column] = X[column].array.take(order)
        else:
            X[:, column] = X[order, column]
    return X


def _inner_splits(ids, y, rules, rows, rng):
    """Split the clean training rows again for tuning, under the same rules as the outer split."""
    inner = rules.take(rows)
    splits = [draw_split(ids[rows], y[rows], inner, rng) for _ in range(INNER_SPLITS)]
    return [(rows[split.clean], rows[split.test]) for split in splits]


def measure(model, X, y, *, scoring, groups=None, time=None, gap=None, coords=None, radius=None,
            embeddings=None, similarity=0.95, param_grid=None, suspect=None, leaks=None, repeats=10,
            random_state=None):
    """Measure how much each kind of data leakage changes a model's score.

    `model` is a scikit-learn estimator or pipeline, or a function
    `fit_predict(X_train, y_train, X_test)` that returns predictions. With a function,
    `scoring` must be a callable `(y_true, y_pred)` where higher is better.
    """
    if issparse(X):
        X = X.tocsr()
    elif not hasattr(X, "iloc"):
        X = np.asarray(X)
    n = X.shape[0]
    y = np.asarray(y)
    if y.shape != (n,):
        raise ValueError(f"y must be one-dimensional with {n} rows, like X")
    if repeats < 2:
        raise ValueError("repeats must be at least 2")
    if isinstance(leaks, str):
        leaks = [leaks]
    unknown = set(leaks or []) - set(CODES)
    if unknown:
        raise ValueError(f"unknown leaks: {', '.join(sorted(unknown))}. Choose from {', '.join(CODES)}")
    wanted = [leak for leak in CODES if leaks is None or leak in leaks]
    rules = _rules(n, groups, time, gap, coords, radius, embeddings, similarity)
    rng = np.random.default_rng(random_state)

    rows = {leak: [] for leak in wanted}
    steps, settings, columns = [], [], []
    if hasattr(model, "fit"):
        pipe = model if isinstance(model, Pipeline) else make_pipeline(model)
        scorer = check_scoring(pipe, scoring=scoring)

        def score(train, test, leak_step=None, pipe=pipe, X=X):
            return score_pipeline(pipe, X, y, train, test, scorer, rng, leak_step)

        steps = [(name, leak) for name, leak in leaky_steps(pipe) if leak in wanted]
        for leak in set(PIPELINE_LEAKS) & set(wanted) - {leak for _, leak in steps}:
            rows[leak] = [Row(leak, reason="no such step in the pipeline")]
        if param_grid is not None:
            prefix = "" if isinstance(model, Pipeline) else pipe.steps[0][0] + "__"
            settings = [
                clone(pipe).set_params(**{prefix + name: value for name, value in params.items()})
                for params in ParameterGrid(param_grid)]
        if suspect is not None:
            columns = _suspect_columns(X, suspect)
        if "tuning" in wanted and not settings:
            rows["tuning"] = [Row("tuning", reason="pass param_grid=")]
        if "suspect" in wanted and not columns:
            rows["suspect"] = [Row("suspect", reason="pass suspect=")]
    else:
        if not callable(scoring):
            raise ValueError("scoring must be a callable (y_true, y_pred) when the model is a function")

        def score(train, test):
            return float(scoring(y[test], model(take(X, train), y[train], take(X, test))))

        for leak in {*PIPELINE_LEAKS, "tuning", "suspect"} & set(wanted):
            rows[leak] = [Row(leak, reason="needs a scikit-learn pipeline")]

    ids = row_ids(X)
    codes = class_codes(y)
    splits = [draw_split(ids, y, rules, rng) for _ in range(repeats)]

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

    review = bool(columns) and "suspect" in wanted
    tune = bool(settings) and "tuning" in wanted
    if tune:
        try:
            inner = [_inner_splits(ids, y, rules, split.clean, rng) for split in splits]
        except NoSplit:
            tune = False
            reason = "too few rows, or too few of one class, to tune inside the training rows"
            rows["tuning"] = [Row("tuning", reason=reason)]
    compared = len(split_leaks) + len(steps) + review
    fits = (1 + compared if compared else 0) + tune * len(settings) * (INNER_SPLITS + 1)
    print(f"leakgap: up to {repeats * fits} fits", file=sys.stderr)

    if compared:
        clean = [score(split.clean, split.test) for split in splits]
    for leak in split_leaks:
        leaky = []
        for split, clean_score in zip(splits, clean):
            if len(split.leaks[leak]) == 0:
                leaky.append(clean_score)
                continue
            leaky.append(score(draw_leaky(split, leak, codes, rng), split.test))
        rows[leak] = [_measured(leak, clean, leaky, splits)]

    for step, leak in steps:
        try:
            leaky = [score(split.clean, split.test, step) for split in splits]
        except SparseResampling:
            rows[leak].append(Row(leak, step, reason="resampling sparse data is not supported"))
        else:
            rows[leak].append(_measured(leak, clean, leaky, splits, step))

    if review:
        shuffled = [
            score(split.clean, split.test, X=_shuffle_columns(X, columns, split, rng))
            for split in splits]
        row = _measured("suspect", shuffled, clean, splits, ", ".join(map(str, columns)))
        row.result = "REVIEW"
        rows["suspect"] = [row]

    if tune:
        chosen, best = [], []
        for split, folds in zip(splits, inner):
            validation = [
                np.mean([score(*fold, pipe=setting) for fold in folds]) for setting in settings]
            test = [score(split.clean, split.test, pipe=setting) for setting in settings]
            chosen.append(test[int(np.argmax(validation))])
            best.append(max(test))
        rows["tuning"] = [_measured("tuning", chosen, best, splits)]

    return Report([row for leak in wanted for row in rows[leak]])
