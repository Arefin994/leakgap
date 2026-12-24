from collections import Counter

import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from leakgap._pipeline import SparseResampling, leaky_steps, score_pipeline

accuracy = get_scorer("accuracy")
TRAIN, TEST = np.arange(80), np.arange(80, 100)
SEEN = []


class Recorder(TransformerMixin, BaseEstimator):
    def fit(self, X, y=None):
        SEEN.append(len(X))
        return self

    def transform(self, X):
        return X


class RecordingModel(ClassifierMixin, BaseEstimator):
    def fit(self, X, y):
        SEEN.append((np.asarray(X), np.asarray(y)))
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.full(len(X), self.classes_[0])


@pytest.fixture(autouse=True)
def clear():
    SEEN.clear()


def noise(rows=100, columns=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)), np.tile([0, 1], rows // 2)


def run(pipe, X, y, leak_step=None, seed=0):
    return score_pipeline(pipe, X, y, TRAIN, TEST, accuracy, np.random.default_rng(seed), leak_step)


@pytest.mark.parametrize("wrap", [np.asarray, pd.DataFrame])
def test_clean_run_equals_sklearn(wrap):
    X, y = noise(columns=20)
    pipe = make_pipeline(StandardScaler(), SelectKBest(k=5), LogisticRegression())
    X = wrap(X)
    rows = X.iloc if isinstance(X, pd.DataFrame) else X
    expected = accuracy(clone(pipe).fit(rows[TRAIN], y[TRAIN]), rows[TEST], y[TEST])
    assert run(pipe, X, y) == expected


def test_only_the_leaking_step_sees_test_rows():
    X, y = noise()
    pipe = make_pipeline(Recorder(), LogisticRegression())
    run(pipe, X, y)
    run(pipe, X, y, "recorder")
    assert SEEN == [80, 100]


def test_leaking_selector_inflates_pure_noise():
    pipe = make_pipeline(SelectKBest(k=10), LogisticRegression())
    gaps = []
    for seed in range(10):
        X, y = noise(columns=2000, seed=seed)
        gaps.append(run(pipe, X, y, "selectkbest") - run(pipe, X, y))
    assert np.mean(gaps) > 0.15


def oversampled(leak_step):
    X, _ = noise()
    y = np.zeros(100, int)
    y[::10] = 1
    pipe = make_imb_pipeline(RandomOverSampler(random_state=0), RecordingModel())
    run(pipe, X, y, leak_step)
    X_fit, y_fit = SEEN[-1]
    copies = sum((X_fit == row).all(axis=1).sum() for row in X[TEST])
    return copies, Counter(y_fit.tolist())


def test_oversampler_copies_of_test_rows_are_kept():
    clean_copies, clean_counts = oversampled(None)
    leaky_copies, leaky_counts = oversampled("randomoversampler")
    assert clean_copies == 0
    assert leaky_copies > 0
    assert leaky_counts == clean_counts


def test_original_test_rows_are_removed_after_smote():
    X, _ = noise()
    y = np.zeros(100, int)
    y[::5] = 1
    pipe = make_imb_pipeline(SMOTE(random_state=0), RecordingModel())
    run(pipe, X, y, "smote")
    assert not any((SEEN[-1][0] == row).all(axis=1).any() for row in X[TEST])


def test_sparse_preprocessing_works():
    X = np.random.default_rng(0).integers(0, 5, (100, 3))
    pipe = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression())
    assert 0 <= run(pipe, X, noise()[1], "onehotencoder") <= 1


def test_sparse_resampling_raises():
    X = np.random.default_rng(0).integers(0, 5, (100, 3))
    pipe = make_imb_pipeline(
        OneHotEncoder(handle_unknown="ignore"), RandomOverSampler(), LogisticRegression())
    with pytest.raises(SparseResampling):
        run(pipe, X, noise()[1], "randomoversampler")


def test_step_kinds():
    pipe = ImbPipeline([
        ("scale", StandardScaler()), ("smote", SMOTE()), ("skip", "passthrough"), ("none", None),
        ("kbest", SelectKBest()), ("model", LogisticRegression())])
    assert leaky_steps(pipe) == [
        ("scale", "preprocessing"), ("smote", "resampling"), ("kbest", "selection")]


class FitOnly(BaseEstimator):
    """A transformer without fit_transform, which scikit-learn pipelines accept."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X


def test_transformer_without_fit_transform():
    X, y = noise()
    pipe = make_pipeline(FitOnly(), LogisticRegression())
    assert run(pipe, X, y) == run(pipe, X, y, "fitonly")
