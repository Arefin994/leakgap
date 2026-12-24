"""Does leakgap find leaks that are known to be there, and stay quiet when there are none?"""
import numpy as np
import pytest
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from leakgap import measure
from test_measure import row

RNG = np.random.default_rng(0)
NEAREST = KNeighborsClassifier(1)


def coin(n):
    return RNG.integers(0, 2, n)


class MeanEncoder(TransformerMixin, BaseEstimator):
    """Replace each category with its mean label, without cross-fitting."""

    def fit(self, X, y):
        self.overall_ = np.mean(y)
        self.means_ = {value: np.mean(y[X[:, 0] == value]) for value in np.unique(X)}
        return self

    def transform(self, X):
        return np.array([[self.means_.get(value, self.overall_)] for value in X[:, 0]])


def groups():
    g = np.repeat(np.arange(60), 5)
    X = RNG.normal(size=(60, 10))[g] + 0.1 * RNG.normal(size=(300, 10))
    return NEAREST, X, coin(60)[g], {"groups": g}


def exact_duplicates():
    source = np.repeat(np.arange(150), 2)
    return NEAREST, RNG.normal(size=(150, 10))[source], coin(150)[source], {}


def near_duplicates():
    model, X, y, _ = exact_duplicates()
    X = X + 1e-3 * RNG.normal(size=X.shape)
    return model, X, y, {"embeddings": X}


def spatial():
    c = RNG.uniform(0, 10, (400, 2))
    cells = np.floor(c).astype(int)
    return NEAREST, c, RNG.integers(0, 2, (10, 10))[cells[:, 0], cells[:, 1]], {"coords": c, "radius": 1}


def no_test_set():
    return NEAREST, RNG.normal(size=(300, 5)), coin(300), {}


def temporal():
    """The label changes at random every 20 time steps, and time is the only feature."""
    t = np.arange(600)
    return NEAREST, t.reshape(-1, 1), coin(30)[t // 20], {"time": t}


def windows():
    """What the feature means flips at step 150, so only rows close to the test period help."""
    t = np.arange(600)
    X = RNG.normal(size=(600, 1))
    return NEAREST, X, ((X[:, 0] > 0) ^ (t >= 150)).astype(int), {"time": t, "gap": 120}


def preprocessing():
    X = RNG.integers(0, 2000, (300, 1))
    return make_pipeline(MeanEncoder(), LogisticRegression()), X, coin(300), {}


def selection():
    return make_pipeline(SelectKBest(k=10), LogisticRegression()), RNG.normal(size=(100, 2000)), coin(100), {}


def resampling():
    y = np.zeros(400, int)
    y[:40] = 1
    model = make_imb_pipeline(RandomOverSampler(random_state=0), NEAREST)
    return model, RNG.normal(size=(400, 5)), y, {"scoring": "balanced_accuracy"}


def tuning():
    grid = {"random_state": range(20)}
    model = DecisionTreeClassifier(splitter="random", max_depth=3)
    return model, RNG.normal(size=(100, 20)), coin(100), {"param_grid": grid}


@pytest.mark.parametrize("make", [
    no_test_set, exact_duplicates, near_duplicates, preprocessing, resampling, selection, tuning,
    temporal, windows, groups, spatial], ids=lambda make: make.__name__)
def test_planted_leak_is_found(make):
    model, X, y, options = make()
    options = {"scoring": "accuracy", "random_state": 0, "leaks": [make.__name__], **options}
    report = measure(model, X, y, **options)
    assert row(report, make.__name__).result == "INFLATED", str(report)


@pytest.mark.slow
def test_false_alarm_rate():
    groups = np.repeat(np.arange(50), 6)
    alarms = []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        X = rng.normal(size=(300, 10))
        y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
        report = measure(
            make_pipeline(StandardScaler(), LogisticRegression()), X, y, scoring="accuracy",
            groups=groups, leaks=["groups", "preprocessing"], random_state=seed)
        alarms += [r.result in ("INFLATED", "LOWERED") for r in report.rows]
    print(f"false alarm rate {np.mean(alarms):.3f}")
    assert len(alarms) == 400 and np.mean(alarms) <= 0.10
