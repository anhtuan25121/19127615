"""Unit tests for src/timeseries/anomaly.py with deterministic synthetic data.

They check the calculations, not real-world detection performance.
"""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import anomaly as an


def make_series(values):
    values = np.asarray(values, dtype=float)
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)))


@pytest.fixture
def spiky():
    values = np.random.default_rng(42).normal(20, 1, 300)
    values[50], values[200] = 35, 5  # one high and one low spike
    return make_series(values)


def test_z_scores_use_sample_std():
    series = make_series([1, 2, 3, 4, 10])
    np.testing.assert_allclose(an.z_scores(series), (series - 4) / np.std(series, ddof=1))
    assert an.z_limits(series, 2) == pytest.approx((4 - 2 * series.std(), 4 + 2 * series.std()))


def test_threshold_is_absolute_and_strict():
    scores = make_series([-3.1, -3.0, 0.0, 3.0, 3.1])
    assert list(an.flag(scores, 3.0)) == [True, False, False, False, True]


@pytest.mark.parametrize("score, threshold", [(an.z_scores, 3.0), (an.modified_z_scores, 3.5)])
def test_positive_and_negative_spikes_are_found(spiky, score, threshold):
    flagged = an.flag(score(spiky), threshold)
    assert flagged.iloc[50] and flagged.iloc[200]


def test_constant_series_is_rejected():
    constant = make_series([5.0] * 10)
    with pytest.raises(ValueError, match="Standard deviation"):
        an.z_scores(constant)
    with pytest.raises(ValueError, match="MAD"):
        an.modified_z_scores(constant)


def test_mad_and_modified_z():
    series = make_series([1, 2, 3, 4, 100])
    assert an.median_mad(series) == (3.0, 1.0)
    np.testing.assert_allclose(an.modified_z_scores(series), an.MZ_CONSTANT * (series - 3))
    low, high = an.mad_limits(series, 3.5)
    assert high == pytest.approx(3 + 3.5 / an.MZ_CONSTANT) and low == pytest.approx(6 - high)


def test_zero_mad_with_nonzero_std_is_rejected():
    series = make_series([5, 5, 5, 5, 9])
    assert series.std() > 0
    with pytest.raises(ValueError, match="MAD"):
        an.modified_z_scores(series)


def test_windows_are_trailing_and_aligned_to_end_date():
    series = make_series(range(10))
    windows = an.window_matrix(series, 3)
    assert windows.shape == (8, 3)
    assert windows.index[0] == series.index[2]
    assert list(windows.iloc[0]) == [0, 1, 2]
    assert (windows["lag_0"] == series.loc[windows.index]).all()


def test_windows_do_not_use_future_values(spiky):
    cutoff = spiky.index[150]
    changed = spiky.copy()
    changed[changed.index > cutoff] += 1000
    pd.testing.assert_frame_equal(an.window_matrix(spiky).loc[:cutoff],
                                  an.window_matrix(changed).loc[:cutoff], check_exact=True)


def test_isolation_forest_reproducible_and_original_preserved(spiky):
    original = spiky.copy()
    windows = an.window_matrix(spiky)
    first, threshold = an.isolation_forest(windows, contamination=0.05)
    second, _ = an.isolation_forest(windows, contamination=0.05)
    pd.testing.assert_frame_equal(first, second)
    assert first.index.equals(windows.index)
    assert ((first["score"] > 0) & (first["score"] <= 1)).all()
    assert (first["flag"] == (first["score"] > threshold)).all()
    pd.testing.assert_series_equal(spiky, original)


def test_higher_contamination_gives_a_superset(spiky):
    windows = an.window_matrix(spiky)
    small = an.isolation_forest(windows, contamination=0.01)[0]
    large = an.isolation_forest(windows, contamination=0.05)[0]
    np.testing.assert_allclose(small["score"], large["score"])
    assert large.loc[small["flag"], "flag"].all() and large["flag"].sum() > small["flag"].sum()


def test_common_dates_jaccard_and_votes():
    index = pd.date_range("2020-01-01", periods=5)
    a = pd.Series([True, True, False, False, True], index=index)
    b = pd.Series([True, False, True, False], index=index[1:])
    table = an.common_flags({"a": a, "b": b})
    assert table.index.equals(index[1:])
    # a = {2nd, 5th}, b = {2nd, 4th}: one shared date out of three
    assert an.jaccard(table["a"], table["b"]) == pytest.approx(1 / 3)
    assert list(an.vote_counts(table)) == [1, 2, 1]
    assert an.pairwise(table, lambda x, y: int((x & y).sum())).loc["a", "b"] == 1
    with pytest.raises(ValueError):
        an.jaccard(a, b)


def test_empty_sets():
    empty = pd.Series(False, index=pd.date_range("2020-01-01", periods=3))
    some = empty.copy()
    some.iloc[0] = True
    assert np.isnan(an.jaccard(empty, empty))
    assert an.jaccard(empty, some) == 0.0
    assert list(an.vote_counts(an.common_flags({"a": empty, "b": empty}))) == [3, 0, 0]
