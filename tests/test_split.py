import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from leakgap._split import Rules, draw_split, row_ids

N = 200
Y = np.tile([0, 1], N // 2)


def draw(rules, ids=None, y=Y, seed=0):
    ids = np.arange(len(y)) if ids is None else ids
    return draw_split(ids, y, rules, np.random.default_rng(seed))


def test_groups_are_kept_out_of_clean():
    g = np.repeat(np.arange(40), 5)
    s = draw(Rules(groups=g))
    assert not set(g[s.clean]) & set(g[s.test])
    assert len(s.leaks["groups"]) and set(g[s.leaks["groups"]]) <= set(g[s.test])


def test_parts_do_not_overlap():
    s = draw(Rules(groups=np.repeat(np.arange(40), 5)))
    assert not set(s.test) & set(s.clean)
    assert not set(s.clean) & set(s.leaks["groups"])
    assert len(s.test) == pytest.approx(0.2 * N, abs=5)


def check_time(t, gap, s):
    start = t[s.test].min()
    assert t[s.clean].max() < start - gap
    assert len(s.leaks["windows"]) and len(s.leaks["temporal"])
    assert (t[s.leaks["windows"]] >= start - gap).all() and (t[s.leaks["windows"]] < start).all()
    assert (t[s.leaks["temporal"]] >= start).all()


def test_clean_rows_are_older_than_test_minus_gap():
    t = np.random.default_rng(1).permutation(N)
    check_time(t, 5, draw(Rules(time=t, gap=5)))


def test_datetime_time_with_timedelta_gap():
    t = pd.Series(pd.date_range("2024-01-01", periods=N)).to_numpy()
    gap = pd.Timedelta("5D").to_timedelta64()
    check_time(t, gap, draw(Rules(time=t, gap=gap)))


def test_spatial_clean_rows_are_outside_radius():
    c = np.random.default_rng(0).uniform(0, 10, (N, 2))
    s = draw(Rules(coords=c, radius=1))
    assert cKDTree(c[s.test]).query(c[s.clean])[0].min() > 1
    assert len(s.leaks["spatial"])


def test_exact_and_near_duplicates_are_separate():
    X = np.random.default_rng(0).normal(size=(N, 20))
    X[100:150] = X[:50]
    X[150:] = X[50:100] + 1e-3
    s = draw(Rules(embeddings=X), ids=row_ids(X))
    assert not set(s.leaks["exact_duplicates"]) & set(s.leaks["near_duplicates"])
    assert len(s.leaks["exact_duplicates"]) and len(s.leaks["near_duplicates"])


@pytest.mark.parametrize("wrap", [
    np.asarray, pd.DataFrame, lambda a: np.asarray(a, dtype=object), csr_matrix])
def test_row_ids_treat_nan_as_equal(wrap):
    ids = row_ids(wrap([[1, np.nan], [1, np.nan], [2, 0]]))
    assert ids[0] == ids[1] != ids[2]


def test_row_ids_on_paths():
    ids = row_ids(np.array(["a.png", "b.png", "a.png"]))
    assert ids[0] == ids[2] != ids[1]


def test_row_with_two_problems_is_in_no_leak():
    g = np.repeat(np.arange(40), 5)
    s = draw(Rules(groups=g), ids=g)
    assert "exact_duplicates" in s.found and len(s.leaks["exact_duplicates"]) == 0


def test_rare_class_is_redrawn():
    y = np.zeros(N, int)
    y[:6] = 1
    splits = [draw(Rules(), y=y, seed=seed) for seed in range(50)]
    assert all(len(set(y[s.test])) == 2 and len(set(y[s.clean])) == 2 for s in splits)


def test_regression_target_is_not_treated_as_classes():
    assert len(draw(Rules(), y=np.full(N, 0.5)).test)


def test_single_group_raises():
    with pytest.raises(ValueError, match="groups"):
        draw(Rules(groups=np.zeros(N)))


def test_group_choice_does_not_favour_big_groups():
    # one group of 40 rows, 160 groups of 1: picked first about 1 time in 161, not 1 in 5
    g = np.r_[np.zeros(40, int), np.arange(1, 161)]
    with_big = [np.any(g[draw(Rules(groups=g), seed=seed).test] == 0) for seed in range(200)]
    # a fifth of 200 rows needs about 40 small groups, so the big one is reached about 23% of the time
    assert np.mean(with_big) < 0.4


@pytest.mark.parametrize("radius", [0.25, 0.5, 1])
def test_dense_map_keeps_enough_training_rows(radius):
    c = np.random.default_rng(0).uniform(0, 10, (2000, 2))
    y = np.tile([0, 1], 1000)
    for seed in range(5):
        s = draw(Rules(coords=c, radius=radius), y=y, seed=seed)
        assert len(s.clean) >= 600 and len(s.leaks["spatial"]) >= 200


@pytest.mark.parametrize("users, visits", [(50, 40), (200, 10), (20, 100)])
def test_repeated_visits_over_time(users, visits):
    g, t = np.tile(np.arange(users), visits), np.repeat(np.arange(visits), users)
    y = np.random.default_rng(0).integers(0, 2, len(g))
    for seed in range(5):
        s = draw(Rules(groups=g, time=t), y=y, seed=seed)
        assert not set(g[s.clean]) & set(g[s.test])
        assert t[s.clean].max() < t[s.test].min()
        assert len(s.leaks["groups"]) and len(s.leaks["temporal"])


def test_every_class_is_kept_when_possible():
    y = np.r_[np.full(9, 2), np.tile([0, 1], 146)][:300]
    for seed in range(40):
        s = draw(Rules(), y=y, seed=seed)
        assert len(set(y[s.test])) == len(set(y[s.clean])) == 3


def test_integer_regression_target_still_splits():
    assert len(draw(Rules(), y=np.arange(N)).test)


@pytest.mark.parametrize("rules, hint, absent", [
    (Rules(embeddings=np.random.default_rng(0).uniform(9, 10, (N, 5))), "similarity", "radius"),
    (Rules(time=np.r_[np.zeros(20), np.ones(180)]), "time", "groups"),
    (Rules(coords=np.random.default_rng(0).uniform(size=(N, 2)), radius=9), "radius", "groups")])
def test_error_names_the_inputs_in_use(rules, hint, absent):
    with pytest.raises(ValueError, match=hint) as error:
        draw(rules)
    assert absent not in str(error.value)
