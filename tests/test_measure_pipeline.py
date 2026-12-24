import numpy as np
import pandas as pd
import pytest
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, clone
from sklearn.compose import make_column_transformer
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder, StandardScaler

from leakgap import measure
from leakgap._measure import _inner_splits
from leakgap._split import Rules
from test_measure import row


def noise(rows=100, columns=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(rows, columns)), rng.permutation(np.tile([0, 1], rows // 2))


def test_selection_on_noise_is_inflated():
    X, y = noise(columns=2000)
    pipe = make_pipeline(SelectKBest(k=10), LogisticRegression())
    r = row(measure(pipe, X, y, scoring="accuracy", random_state=0), "selection")
    assert (r.result, r.detail) == ("INFLATED", "selectkbest")


def test_each_step_gets_a_row():
    X, y = noise()
    pipe = make_pipeline(StandardScaler(), MinMaxScaler(), LogisticRegression())
    report = measure(pipe, X, y, scoring="accuracy", leaks=["preprocessing", "selection"])
    assert [(r.leak, r.detail) for r in report.rows] == [
        ("preprocessing", "standardscaler"), ("preprocessing", "minmaxscaler"), ("selection", "")]
    assert report.rows[-1].reason == "no such step in the pipeline"


@pytest.mark.parametrize("extra", [
    {}, {"groups": np.repeat(np.arange(25), 4)}, {"time": np.arange(100)[::-1]}])
def test_tuning_gap_is_never_negative(extra):
    X, y = noise()
    report = measure(KNeighborsClassifier(), X, y, scoring="accuracy", leaks=["tuning"],
                     param_grid={"n_neighbors": range(1, 11)}, repeats=3, random_state=0, **extra)
    assert row(report, "tuning").gap >= 0
    assert (report.to_frame()["leaky"] >= report.to_frame()["clean"]).all()


def test_tuning_accepts_pipeline_parameter_names():
    X, y = noise()
    pipe = make_pipeline(StandardScaler(), LogisticRegression())
    report = measure(pipe, X, y, scoring="accuracy", leaks=["tuning"], repeats=2,
                     param_grid={"logisticregression__C": [0.1, 1]})
    assert row(report, "tuning").gap is not None


def test_unknown_parameter_raises():
    X, y = noise()
    with pytest.raises(ValueError, match="tyop"):
        measure(LogisticRegression(), X, y, scoring="accuracy", param_grid={"tyop": [1]})


def test_suspect_feature_is_review_with_gap():
    X, y = noise()
    X = pd.DataFrame(X, columns=list("abcde")).assign(code=y)
    r = row(measure(LogisticRegression(), X, y, scoring="accuracy", suspect=["code"]), "suspect")
    assert (r.result, r.detail) == ("REVIEW", "code")
    assert r.gap > 0.2 and r.leaky > r.clean


def test_suspect_does_not_change_the_input():
    X, y = noise()
    X = pd.DataFrame(X, columns=list("abcde"))
    before = X.copy()
    measure(LogisticRegression(), X, y, scoring="accuracy", suspect=["a"], repeats=2)
    pd.testing.assert_frame_equal(X, before)


def test_suspect_works_with_column_transformer():
    X, y = noise()
    X = pd.DataFrame(X, columns=list("abcde")).assign(code=pd.Categorical(np.where(y, "x", "z")))
    pipe = make_pipeline(
        make_column_transformer((OneHotEncoder(), ["code"]), remainder="passthrough"),
        LogisticRegression())
    r = row(measure(pipe, X, y, scoring="accuracy", suspect=["code"]), "suspect")
    assert r.gap > 0.2


def test_suspect_by_position_on_arrays():
    X, y = noise()
    r = row(measure(LogisticRegression(), np.c_[X, y], y, scoring="accuracy", suspect=[5]), "suspect")
    assert r.gap > 0.2


@pytest.mark.parametrize("X, suspect", [
    (pd.DataFrame(noise()[0], columns=list("abcde")), ["f"]), (noise()[0], [5])])
def test_unknown_suspect_raises(X, suspect):
    with pytest.raises(ValueError, match="suspect"):
        measure(LogisticRegression(), X, noise()[1], scoring="accuracy", suspect=suspect)


def test_function_model_skips_pipeline_leaks():
    X, y = noise()
    report = measure(lambda a, b, c: np.zeros(len(c)), X, y, scoring=accuracy_score)
    for leak in ["preprocessing", "resampling", "selection", "tuning", "suspect"]:
        assert row(report, leak).reason == "needs a scikit-learn pipeline"


def test_tuning_and_suspect_ask_for_their_inputs():
    X, y = noise()
    report = measure(LogisticRegression(), X, y, scoring="accuracy")
    assert row(report, "tuning").reason == "pass param_grid="
    assert row(report, "suspect").reason == "pass suspect="


def test_sparse_resampling_is_not_tested():
    X = np.random.default_rng(0).integers(0, 5, (100, 3))
    pipe = make_imb_pipeline(
        OneHotEncoder(handle_unknown="ignore"), RandomOverSampler(), LogisticRegression())
    r = row(measure(pipe, X, noise()[1], scoring="accuracy"), "resampling")
    assert (r.result, r.reason) == ("NOT TESTED", "resampling sparse data is not supported")


def test_report_covers_every_leak_in_order():
    X, y = noise()
    frame = measure(LogisticRegression(), X, y, scoring="accuracy").to_frame()
    assert list(frame["leak"]) == [
        "no_test_set", "exact_duplicates", "near_duplicates", "preprocessing", "resampling",
        "selection", "tuning", "suspect", "temporal", "windows", "groups", "spatial"]


def test_announced_fits_are_an_upper_bound(capsys):
    X, y = noise()
    fits = []

    class Counting(LogisticRegression):
        def fit(self, X, y):
            fits.append(1)
            return super().fit(X, y)

    measure(make_pipeline(StandardScaler(), Counting()), X, y, scoring="accuracy", repeats=2,
            leaks=["preprocessing", "suspect", "tuning"], suspect=[0],
            param_grid={"counting__C": [0.1, 1, 10]})
    # per repeat: clean, scaler, suspect, and 3 settings x (3 folds + 1)
    assert "up to 30 fits" in capsys.readouterr().err
    assert len(fits) == 30


def test_tuning_folds_follow_every_rule():
    rng = np.random.default_rng(0)
    n = 1000
    g, t = np.tile(np.arange(50), 20), np.repeat(np.arange(20), 50)
    rows = np.sort(rng.choice(n, 800, replace=False))
    rules = Rules(groups=g, time=t, gap=1)
    folds = _inner_splits(np.arange(n), rng.integers(0, 2, n), rules, rows, rng)
    assert len(folds) == 3
    for train, validation in folds:
        assert set(train) | set(validation) <= set(rows)
        assert not set(g[train]) & set(g[validation])
        assert t[train].max() < t[validation].min() - 1


@pytest.mark.parametrize("near", [False, True])
def test_duplicates_do_not_pass_for_a_tuning_leak(near):
    """With copies in both inner folds, tuning would pick 1 neighbour and blame the test set."""
    gaps, clean = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        source = rng.permutation(np.repeat(np.arange(300), 3))
        X = rng.normal(size=(300, 5))
        y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)[source]
        X = X[source] + near * 1e-4 * rng.normal(size=(900, 5))
        r = row(measure(KNeighborsClassifier(), X, y, scoring="accuracy", leaks=["tuning"],
                        param_grid={"n_neighbors": [1, 51]}, embeddings=X if near else None,
                        similarity=0.9999, random_state=seed), "tuning")
        gaps.append(r.gap)
        clean.append(r.clean)
    assert np.mean(gaps) < 0.03
    assert np.mean(clean) > 0.66  # 51 neighbours scores about 0.70, 1 neighbour about 0.63


def test_tuning_with_too_little_data_is_not_tested():
    X, _ = noise(200)
    y = np.zeros(200, int)
    y[[3, 60, 120, 180]] = 1
    r = row(measure(KNeighborsClassifier(), X, y, scoring="accuracy", leaks=["tuning"],
                    param_grid={"n_neighbors": [1, 3]}, random_state=0), "tuning")
    assert (r.result, r.reason) == ("NOT TESTED", "too few rows, or too few of one class, to tune inside the training rows")


class DoNothing(BaseEstimator):
    def fit_resample(self, X, y):
        return X, y


class DropSome(BaseEstimator):
    """Remove a random tenth of the rows and shuffle the rest, without saying which."""

    def fit_resample(self, X, y):
        keep = np.random.default_rng(0).permutation(len(y))[len(y) // 10:]
        return X[keep], y[keep]


@pytest.mark.parametrize("sampler", [DoNothing(), RandomUnderSampler(random_state=0), DropSome()],
                         ids=lambda s: type(s).__name__)
def test_resampling_after_binning_gives_no_false_alarm(sampler):
    """Binning makes many training rows equal to test rows. That is not a resampling leak."""
    gaps, alarms = [], []
    for seed in range(40):
        rng = np.random.default_rng(seed)
        X, y = rng.normal(size=(300, 2)), rng.permutation(np.r_[np.zeros(200, int), np.ones(100, int)])
        bins = KBinsDiscretizer(6, encode="ordinal", quantile_method="averaged_inverted_cdf")
        pipe = make_imb_pipeline(bins, clone(sampler), KNeighborsClassifier(1))
        r = row(measure(pipe, X, y, scoring="balanced_accuracy", leaks=["resampling"], random_state=seed), "resampling")
        gaps.append(r.gap)
        alarms.append(r.result in ("INFLATED", "LOWERED"))
    assert abs(np.mean(gaps)) < 0.03 and np.mean(alarms) <= 0.1
