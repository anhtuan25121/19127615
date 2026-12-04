"""Unit tests for src/timeseries/decomposition.py with a small weekly-season series."""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import decomposition as dc

PERIOD = 7


@pytest.fixture
def series():
    index = pd.date_range("2020-01-01", periods=140)
    t = np.arange(140)
    noise = np.random.default_rng(42).normal(0, 0.5, 140)
    return pd.Series(20 + 0.05 * t + 5 * np.sin(2 * np.pi * t / PERIOD) + noise, index=index)


@pytest.mark.parametrize("model", ["additive", "multiplicative"])
def test_classical_reconstruction_and_boundaries(series, model):
    parts = dc.classical(series, model, PERIOD)
    assert dc.reconstruction_gap(parts, model) < 1e-10
    # Centered window of 7: three values are lost at each end, nothing is filled.
    for column in ("trend", "resid"):
        assert parts[column].isna().sum() == 6
        assert parts[column].iloc[3:-3].notna().all()
    assert parts["seasonal"].notna().all()
    centre = 1 if model == "multiplicative" else 0
    assert parts["seasonal"].iloc[:PERIOD].mean() == pytest.approx(centre, abs=1e-10)


def test_stl_reconstruction(series):
    parts = dc.stl(series, PERIOD, seasonal=7)
    assert parts.notna().all().all()
    assert dc.reconstruction_gap(parts) < 1e-10


def test_stl_trend_window_is_odd():
    assert dc.stl_trend_window(365, 13) == 619
    assert dc.stl_trend_window(7, 7) % 2 == 1


def test_input_validation(series):
    bad = series.copy()
    bad.iloc[5] = -1.0
    dc.classical(bad, "additive", PERIOD)  # negative values are fine here
    with pytest.raises(ValueError):
        dc.classical(bad, "multiplicative", PERIOD)
    bad.iloc[5] = np.nan
    for function in (dc.classical, dc.stl):
        with pytest.raises(ValueError):
            function(bad, period=PERIOD)


@pytest.mark.parametrize("model", ["additive", "multiplicative"])
def test_adjusted_series_and_original_preserved(series, model):
    original = series.copy()
    parts = dc.classical(series, model, PERIOD)
    adjusted = dc.adjusted_series(parts, model)
    operation = (lambda a, b: a / b) if model == "multiplicative" else (lambda a, b: a - b)
    np.testing.assert_allclose(adjusted["deseasonalized"], operation(series, parts["seasonal"]))
    np.testing.assert_allclose(adjusted["detrended"].dropna(),
                               operation(series, parts["trend"]).dropna())
    pd.testing.assert_series_equal(series, original)


def test_multiplicative_error_is_in_original_units():
    index = pd.date_range("2020-01-01", periods=2)
    parts = pd.DataFrame({"observed": [22.0, 18.0], "trend": [20.0, 20.0],
                          "seasonal": [1.0, 1.0], "resid": [1.1, 0.9]}, index=index)
    error = dc.error_in_original_units(parts, "multiplicative")
    assert list(error) == [2.0, -2.0]  # degrees, not the ratios 1.1 and 0.9


def test_common_timestamps_and_variance_ratio():
    index = pd.date_range("2020-01-01", periods=6)
    a = pd.Series([np.nan, 1, -1, 1, -1, 1], index=index)
    b = pd.Series([1, 2, -2, 2, -2, np.nan], index=index)
    assert list(dc.common_index({"a": a, "b": b})) == list(index[1:5])
    observed = pd.Series([100, 0, 10, 0, 10, 100], index=index, dtype=float)
    values = a.iloc[1:5]
    # Var(observed) must use only the timestamps of the error, not the 100s.
    assert dc.variance_ratio(values, observed) == pytest.approx(
        np.var(values, ddof=1) / np.var([0, 10, 0, 10], ddof=1))


def test_residual_summary_uses_common_index():
    index = pd.date_range("2018-01-01", periods=900)
    rng = np.random.default_rng(0)
    observed = pd.Series(rng.normal(20, 5, 900), index=index)
    full = pd.Series(rng.normal(size=900), index=index)
    cut = full.copy()
    cut.iloc[:50] = np.nan
    table = dc.residual_summary({"full": full, "cut": cut}, observed)
    assert list(table["n"]) == [850, 850]
    assert table.loc["full"].equals(table.loc["cut"])
    assert list(dc.ljung_box({"full": full, "cut": cut}, lags=(5,)).columns) == ["Q_lag5", "p_lag5"]
