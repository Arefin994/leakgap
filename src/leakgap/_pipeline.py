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


def _original_test_rows(sampler, X, y, X_in, y_in, n_train, rng):
    """Mask the rows of a resampler's output that are the test rows themselves.

    Further copies, and rows built from test rows, are the leak and are not marked.
    """
    n_in = len(y_in)
    if hasattr(sampler, "sample_indices_"):
        source = np.asarray(sampler.sample_indices_)
        return (source >= n_train) & ~pd.Series(source).duplicated().to_numpy()
    ids = row_ids(_stack(X, X_in))
    labels = pd.factorize(np.concatenate([y, y_in]))[0]
    pairs = pd.Series(list(zip(ids, labels)))
    out, given = pairs[:len(y)], pairs[len(y):]
    if len(y) >= n_in and (out[:n_in].to_numpy() == given.to_numpy()).all():
        position = np.arange(len(y))
        return (position >= n_train) & (position < n_in)
    # The resampler also removes rows, so positions are lost. Rows equal in X and y are
    # interchangeable: draw how many of the survivors were test rows, and mark that many.
    from_train, from_test = given[:n_train].value_counts(), given[n_train:].value_counts()
    copies = {}
    for pair, survivors in out.value_counts().items():
        train, test = from_train.get(pair, 0), from_test.get(pair, 0)
        if test:
            copies[pair] = rng.hypergeometric(test, train, min(survivors, train + test))
    # Pick the copies at random: always taking the first would skew models that break ties by order.
    copy_number = out.sample(frac=1, random_state=rng).groupby(out).cumcount().sort_index()
    return (copy_number < out.map(copies).fillna(0)).to_numpy()


def _leaky_resample(step, X_train, y_train, X_test, y_test, rng):
    if issparse(X_train):
        raise SparseResampling
    _, y_clean = clone(step).fit_resample(X_train, y_train)
    X_in, y_in = _stack(X_train, X_test), np.concatenate([y_train, y_test])
    sampler = clone(step)
    X, y = sampler.fit_resample(X_in, y_in)
    y = np.asarray(y)
    keep = ~_original_test_rows(sampler, X, y, X_in, y_in, len(y_train), rng)

    rows = []
    for label, count in zip(*np.unique(y_clean, return_counts=True)):
        available = np.flatnonzero(keep & (y == label))
        rows.append(rng.choice(available, min(count, len(available)), replace=False))
    rows = np.sort(np.concatenate(rows))
    return take(X, rows), y[rows]


def _fit_transform(step, X, y):
    if hasattr(step, "fit_transform"):
        return step.fit_transform(X, y)
    return step.fit(X, y).transform(X)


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
            together = _fit_transform(
                clone(step), _stack(X_train, X_test), np.concatenate([y_train, y_test]))
            n = len(y_train)
            X_train = take(together, np.arange(n))
            X_test = take(together, np.arange(n, n + len(y_test)))
        else:
            step = clone(step)
            X_train = _fit_transform(step, X_train, y_train)
            X_test = step.transform(X_test)
    model = clone(pipe.steps[-1][1]).fit(X_train, y_train)
    return float(scorer(model, X_test, y_test))
