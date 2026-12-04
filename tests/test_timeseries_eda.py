"""Unit tests for src/timeseries/eda.py with small synthetic series."""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import eda


def test_max_lag_follows_the_assignment_formula():
    assert eda.max_lag(4018) == 36  # 10*log10(4018) = 36.04 < 4018/5
    assert eda.max_lag(100) == 20  # both terms equal 20
    assert eda.max_lag(20) == 4  # n/5 is the smaller term


def test_correlation_table_finds_ar1_structure():
    rng = np.random.default_rng(42)
    values = np.zeros(3000)
    for t in range(1, len(values)):
        values[t] = 0.7 * values[t - 1] + rng.normal()
    series = pd.Series(values)
    original = series.copy()
    table = eda.correlation_table(series, nlags=5)
    assert list(table.index) == [1, 2, 3, 4, 5]
    assert table.loc[1, "acf"] == pytest.approx(0.7, abs=0.05)
    assert table.loc[1, "pacf"] == pytest.approx(0.7, abs=0.05)
    assert table.loc[1, "pacf_significant"]
    assert abs(table.loc[2, "pacf"]) < 0.06  # AR(1): PACF cuts off after lag 1
    pd.testing.assert_series_equal(series, original)


def test_correlation_table_rejects_missing_values():
    with pytest.raises(ValueError):
        eda.correlation_table(pd.Series([1.0, None] * 20), nlags=3)


def test_rolling_statistics_are_trailing():
    series = pd.Series(np.arange(10.0), index=pd.date_range("2020-01-01", periods=10))
    result = eda.rolling_statistics(series, windows=(3,))
    assert result["mean_3"].iloc[:2].isna().all()
    assert result["mean_3"].iloc[2] == 1.0  # mean of 0, 1, 2
    assert result["std_3"].iloc[2] == 1.0
    changed = series.copy()
    changed.iloc[5:] = 1000.0  # changing the future must not change the past
    again = eda.rolling_statistics(changed, windows=(3,))
    pd.testing.assert_frame_equal(result.iloc[:5], again.iloc[:5])
