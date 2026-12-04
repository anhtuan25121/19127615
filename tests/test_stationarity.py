"""Unit tests for src/timeseries/stationarity.py with small synthetic series."""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import stationarity as st


def make_series(values):
    values = np.asarray(values, dtype=float)
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)))


@pytest.fixture
def squares():
    return make_series([1, 4, 9, 16, 25])


def test_first_and_second_difference(squares):
    original = squares.copy()
    first = st.first_difference(squares)
    second = st.second_difference(squares)
    assert first.isna().sum() == 1 and list(first.dropna()) == [3, 5, 7, 9]
    assert second.isna().sum() == 2 and list(second.dropna()) == [2, 2, 2]
    pd.testing.assert_series_equal(second, squares.diff().diff())
    pd.testing.assert_series_equal(squares, original)


def test_seasonal_difference_counts(squares):
    result = st.seasonal_difference(squares, period=2)
    assert result.isna().sum() == 2 and list(result.dropna()) == [8, 12, 16]


def test_log_and_box_cox(squares):
    np.testing.assert_allclose(st.log_transform(squares), np.log(squares))
    values, lam, (low, high) = st.box_cox(squares)
    assert low <= lam <= high
    np.testing.assert_allclose(values, (squares ** lam - 1) / lam)


@pytest.mark.parametrize("bad", [[1.0, 0.0, 2.0], [1.0, -3.0, 2.0], [1.0, np.nan, 2.0]])
def test_log_and_box_cox_require_positive_values(bad):
    for function in (st.log_transform, st.box_cox):
        with pytest.raises(ValueError):
            function(make_series(bad))


def test_hypotheses_are_not_reversed():
    noise = make_series(np.random.default_rng(42).normal(size=1000))
    walk = noise.cumsum()
    stationary = st.run_tests(noise)
    unit_root = st.run_tests(walk)
    assert list(stationary["H0"]) == ["unit root", "level stationary", "unit root"]
    # White noise: unit root rejected, stationarity not rejected.
    assert list(stationary["reject_H0"]) == [True, False, True]
    # Random walk: the opposite.
    assert list(unit_root["reject_H0"]) == [False, True, False]
    assert st.combined_reading(stationary) == "unit root rejected, KPSS stationarity not rejected"
    assert st.combined_reading(unit_root) == "evidence of non-stationarity"


def test_result_table_structure():
    table = st.run_tests(make_series(np.random.default_rng(1).normal(size=300)), regression="ct")
    assert list(table.index) == ["ADF", "KPSS", "PP"]
    for column in ("statistic", "p_value", "p_report", "lags", "nobs",
                   "crit_1%", "crit_5%", "crit_10%", "reject_H0", "decision"):
        assert column in table.columns
    assert table.loc["KPSS", "H0"] == "trend stationary"


def test_bounded_kpss_p_values_are_marked():
    noise = make_series(np.random.default_rng(42).normal(size=1000))
    upper = st.kpss_test(noise)
    assert upper["p_bound"] == ">" and upper["p_report"] == "> 0.10"
    lower = st.kpss_test(noise.cumsum())
    assert lower["p_bound"] == "<" and lower["p_report"] == "< 0.01"
    assert st.format_p(0.0) == "< 0.0001"  # never printed as exactly zero


@pytest.mark.parametrize("adf, kpss_, pp, expected", [
    (True, False, True, "unit root rejected, KPSS stationarity not rejected"),
    (False, True, False, "evidence of non-stationarity"),
    (True, True, True, "conflict: unit root and stationarity both rejected"),
    (False, False, False, "inconclusive: neither null rejected"),
    (True, False, False, "mixed: ADF and PP disagree"),
])
def test_combined_reading_of_disagreements(adf, kpss_, pp, expected):
    assert st.combine(adf, kpss_, pp) == expected


def test_diagnostics_detect_seasonality():
    index = pd.date_range("2015-01-01", periods=1500)
    season = pd.Series(10 * np.sin(2 * np.pi * index.day_of_year / 365.25), index=index)
    noisy = season + np.random.default_rng(0).normal(size=len(index))
    result = st.diagnostics(noisy)
    assert result["n"] == 1500 and result["missing_introduced"] == 0
    assert result["month_r2"] > 0.9
    assert result["acf_lag365"] > 0.5
