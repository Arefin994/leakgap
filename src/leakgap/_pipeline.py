import numpy as np
import pandas as pd
from scipy.sparse import issparse, vstack
from sklearn.base import clone

from ._split import row_ids


class SparseResampling(Exception):
    pass


def take(X, rows):
    return X.iloc[rows] if hasattr(X, "iloc") else X[rows]


def _stack(a, b):
    if issparse(a):
        return vstack([a, b], format="csr")
    if hasattr(a, "iloc"):
        return pd.concat([a, b], ignore_index=True)
    return np.concatenate([a, b])


def _active_steps(pipe):
    return [(name, step) for name, step in pipe.steps[:-1] if step not in (None, "passthrough")]


def leaky_steps(pipe):
    """List (step name, leak name) for every step that could leak."""
    kinds = []
    for name, step in _active_steps(pipe):
        if hasattr(step, "fit_resample"):
            kinds.append((name, "resampling"))
        elif hasattr(step, "get_support"):
            kinds.append((name, "selection"))
        else:
            kinds.append((name, "preprocessing"))
    return kinds


def _leaky_resample(step, X_train, y_train, X_test, y_test, rng):
    if issparse(X_train):
        raise SparseResampling
    _, y_clean = clone(step).fit_resample(X_train, y_train)
    X, y = clone(step).fit_resample(_stack(X_train, X_test), np.concatenate([y_train, y_test]))
    y = np.asarray(y)

    # Drop one copy of each test row. Further copies were made by the resampler: they are the leak.
    ids = row_ids(_stack(X, X_test))
    to_drop = pd.Series(ids[len(y):]).value_counts()
    copy_number = pd.Series(ids[:len(y)]).groupby(ids[:len(y)]).cumcount().to_numpy()
    keep = copy_number >= to_drop.reindex(ids[:len(y)], fill_value=0).to_numpy()

    rows = []
    for label, count in zip(*np.unique(y_clean, return_counts=True)):
        available = np.flatnonzero(keep & (y == label))
        rows.append(rng.choice(available, min(count, len(available)), replace=False))
    rows = np.sort(np.concatenate(rows))
    return take(X, rows), y[rows]


def score_pipeline(pipe, X, y, train, test, scorer, rng, leak_step=None):
    """Fit `pipe` on `train` and score it on `test`, letting `leak_step` see the test rows."""
    X_train, y_train = take(X, train), y[train]
    X_test, y_test = take(X, test), y[test]
    for name, step in _active_steps(pipe):
        if hasattr(step, "fit_resample"):
            if name == leak_step:
                X_train, y_train = _leaky_resample(step, X_train, y_train, X_test, y_test, rng)
            else:
                X_train, y_train = clone(step).fit_resample(X_train, y_train)
        elif name == leak_step:
            together = clone(step).fit_transform(
                _stack(X_train, X_test), np.concatenate([y_train, y_test]))
            n = len(y_train)
            X_train = take(together, np.arange(n))
            X_test = take(together, np.arange(n, n + len(y_test)))
        else:
            step = clone(step)
            X_train = step.fit_transform(X_train, y_train)
            X_test = step.transform(X_test)
    model = clone(pipe.steps[-1][1]).fit(X_train, y_train)
    return float(scorer(model, X_test, y_test))
