import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

from leakgap import measure

N = 200
GROUPS = np.repeat(np.arange(40), 5)
NEAREST = KNeighborsClassifier(1)


def planted(seed=0):
    """Rows of a group share a random position and a random label: only memorising helps."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(40, 10))[GROUPS] + 0.1 * rng.normal(size=(N, 10))
    return X, np.tile([0, 1], 20)[rng.permutation(40)][GROUPS]


def row(report, leak):
    return next(r for r in report.rows if r.leak == leak)


class Recorder:
    def __init__(self):
        self.calls = []

    def __call__(self, X_train, y_train, X_test):
        self.calls.append((X_train, X_test))
        return np.zeros(len(X_test), int)


def test_planted_groups_are_inflated():
    X, y = planted()
    report = measure(NEAREST, X, y, scoring="accuracy", groups=GROUPS, random_state=0)
    r = row(report, "groups")
    assert r.result == "INFLATED"
    assert r.gap == pytest.approx(r.leaky - r.clean) and r.gap > 0.2


def test_function_and_estimator_agree():
    X, y = planted()

    def fit_predict(X_train, y_train, X_test):
        return KNeighborsClassifier(1).fit(X_train, y_train).predict(X_test)

    options = dict(groups=GROUPS, leaks=["groups"], random_state=0)
    a = measure(NEAREST, X, y, scoring="accuracy", **options)
    b = measure(fit_predict, X, y, scoring=accuracy_score, **options)
    assert row(a, "groups").gap == row(b, "groups").gap


def test_same_test_rows_and_training_size():
    recorder = Recorder()
    X = np.arange(N)
    measure(recorder, X, planted()[1], scoring=accuracy_score, groups=GROUPS, leaks=["groups"])
    assert len(recorder.calls) == 20
    for (clean_train, clean_test), (leaky_train, leaky_test) in zip(
            recorder.calls[:10], recorder.calls[10:]):
        assert np.array_equal(clean_test, leaky_test)
        assert len(clean_train) == len(leaky_train)
        assert not np.array_equal(clean_train, leaky_train)
        assert not set(leaky_train) & set(leaky_test)


def test_missing_inputs_are_explained():
    X, y = planted()
    report = measure(NEAREST, X, y, scoring="accuracy")
    reasons = {r.leak: r.reason for r in report.rows if r.result == "NOT TESTED"}
    assert reasons["near_duplicates"] == "pass embeddings="
    assert reasons["temporal"] == "pass time="
    assert reasons["windows"] == "pass time= and gap="
    assert reasons["groups"] == "pass groups="
    assert reasons["spatial"] == "pass coords= and radius="


def test_no_duplicates():
    X, y = planted()
    r = row(measure(NEAREST, X, y, scoring="accuracy"), "exact_duplicates")
    assert r.result == "NONE FOUND" and r.gap is None


def test_leak_hidden_by_another_leak():
    X, y = planted()
    X = X[GROUPS * 5]  # duplicates only within groups
    r = row(measure(NEAREST, X, y, scoring="accuracy", groups=GROUPS), "exact_duplicates")
    assert (r.result, r.reason) == ("NOT TESTED", "every affected row also has another leak")


def test_shuffled_string_index_gives_same_report():
    X, y = planted()
    a = pd.DataFrame(X)
    b = a.set_axis([f"r{i}" for i in np.random.default_rng(0).permutation(N)])
    frames = [
        measure(NEAREST, data, pd.Series(y, index=data.index), scoring="accuracy",
                groups=pd.Series(GROUPS, index=data.index), random_state=0).to_frame()
        for data in (a, b)]
    pd.testing.assert_frame_equal(*frames)


def test_function_model_works_on_image_paths():
    paths = np.array([f"{i}.png" for i in range(N)])
    report = measure(Recorder(), paths, planted()[1], scoring=accuracy_score, groups=GROUPS)
    assert row(report, "groups").result in {"INFLATED", "NO EFFECT SEEN", "LOWERED"}


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("gap", ["5D", np.timedelta64(5, "D")])
def test_timezone_aware_time_and_timedelta_gap(gap):
    X, y = planted()
    time = pd.date_range("2024-01-01", periods=N, tz="Asia/Dhaka")
    report = measure(NEAREST, X, y, scoring="accuracy", time=time, gap=gap)
    assert row(report, "temporal").gap is not None and row(report, "windows").gap is not None


def test_leaks_limits_the_report():
    X, y = planted()
    report = measure(NEAREST, X, y, scoring="accuracy", groups=GROUPS, leaks=["groups"])
    assert [r.leak for r in report.rows] == ["groups"]


def test_fit_count_is_announced(capsys):
    X, y = planted()
    measure(NEAREST, X, y, scoring="accuracy", groups=GROUPS, leaks=["groups"], repeats=3)
    assert "leakgap: up to 6 fits" in capsys.readouterr().err


TIME = np.arange(N, dtype=float)


@pytest.mark.parametrize("kwargs, match", [
    ({"groups": [1, 2]}, "groups"),
    ({"groups": np.where(TIME == 3, np.nan, TIME)}, "groups"),
    ({"time": np.where(TIME == 3, np.nan, TIME)}, "time"),
    ({"time": [f"day {i}" for i in range(N)]}, "time"),
    ({"coords": np.where(TIME == 3, np.nan, TIME), "radius": 1}, "coords"),
    ({"leaks": ["tyop"]}, "tyop"), ({"repeats": 1}, "repeats"),
    ({"gap": 5}, "time"), ({"time": TIME, "gap": -1}, "gap"),
    ({"time": pd.date_range("2024", periods=N), "gap": 5}, "gap"),
    ({"coords": np.ones((N, 2))}, "radius"), ({"radius": 1}, "coords"),
    ({"coords": np.ones((N, 2)), "radius": 0}, "radius"),
    ({"y": [0, 1]}, "y"), ({"scoring": "accuracy"}, "scoring")])
def test_bad_input_raises_before_training(kwargs, match):
    recorder = Recorder()
    arguments = {"X": np.arange(N), "y": planted()[1], "scoring": accuracy_score, **kwargs}
    with pytest.raises(ValueError, match=match):
        measure(recorder, **arguments)
    assert recorder.calls == []


def test_model_errors_pass_through():
    def broken(X_train, y_train, X_test):
        raise KeyError("mine")

    with pytest.raises(KeyError, match="mine"):
        measure(broken, np.arange(N), planted()[1], scoring=accuracy_score)


def test_nan_score_raises():
    with pytest.raises(ValueError, match="NaN"):
        measure(Recorder(), np.arange(N), planted()[1], scoring=lambda a, b: np.nan)


def test_leaky_training_rows_keep_both_classes():
    y = np.zeros(N, int)
    y[np.random.default_rng(0).choice(N, 6, replace=False)] = 1

    def needs_both(X_train, y_train, X_test):
        assert len(set(y_train)) == 2
        return np.zeros(len(X_test), int)

    for seed in range(40):
        measure(needs_both, np.arange(N), y, scoring=accuracy_score, time=TIME,
                leaks=["temporal"], repeats=2, random_state=seed)


@pytest.mark.parametrize("similarity", [95, 0, -1])
def test_similarity_must_be_a_fraction(similarity):
    X, y = planted()
    with pytest.raises(ValueError, match="similarity"):
        measure(NEAREST, X, y, scoring="accuracy", embeddings=X, similarity=similarity)


def test_leaks_accepts_a_single_name():
    X, y = np.arange(100.0).reshape(-1, 1), np.tile([0, 1], 50)
    report = measure(KNeighborsClassifier(1), X, y, scoring="accuracy", leaks="no_test_set", repeats=2)
    assert [r.leak for r in report.rows] == ["no_test_set"]


@pytest.mark.parametrize("gap", ["7D", np.timedelta64(7, "D")])
def test_duration_gap_with_numeric_time_is_explained(gap):
    X, y = np.arange(100.0).reshape(-1, 1), np.tile([0, 1], 50)
    with pytest.raises(ValueError, match="gap must be a number when time holds numbers"):
        measure(KNeighborsClassifier(1), X, y, scoring="accuracy", time=np.arange(100), gap=gap)


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize("gap", ["-5D", pd.Timedelta(days=-5), np.timedelta64(-5, "D")])
def test_negative_duration_gap_is_rejected(gap):
    X, y = planted()
    time = pd.date_range("2024-01-01", periods=N)
    with pytest.raises(ValueError, match="gap must not be negative"):
        measure(NEAREST, X, y, scoring="accuracy", time=time, gap=gap)
