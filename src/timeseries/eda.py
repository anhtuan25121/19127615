"""Small reusable functions for the time-series EDA (task T10, requirement A1).

Nothing here changes the input data.
"""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, pacf


def max_lag(n):
    """Maximum lag suggested in the assignment: int(min(10*log10(n), n/5))."""
    if n < 10:
        raise ValueError("The series is too short")
    return int(min(10 * np.log10(n), n / 5))


def correlation_table(series, nlags, alpha=0.05):
    """ACF and PACF for lags 1..nlags with (1 - alpha) confidence intervals.

    A lag is marked significant when its interval does not contain zero.
    ACF intervals use Bartlett's formula; PACF intervals are +/- z/sqrt(n).
    """
    if series.isna().any():
        raise ValueError("ACF/PACF need a series without missing values")
    acf_values, acf_ci = acf(series, nlags=nlags, alpha=alpha, fft=True,
                            result_object=False)
    pacf_values, pacf_ci = pacf(series, nlags=nlags, alpha=alpha, method="ywm")
    table = pd.DataFrame({
        "acf": acf_values,
        "acf_significant": (acf_ci[:, 0] > 0) | (acf_ci[:, 1] < 0),
        "pacf": pacf_values,
        "pacf_significant": (pacf_ci[:, 0] > 0) | (pacf_ci[:, 1] < 0),
    })
    table.index.name = "lag"
    return table.iloc[1:]  # lag 0 is always 1


def rolling_statistics(series, windows=(7, 30, 90)):
    """Trailing rolling mean and sample standard deviation (ddof=1).

    The value at day t uses days t-w+1 .. t only (never the future). The first
    w-1 days are NaN because the window is not full yet.
    """
    columns = {}
    for window in windows:
        rolling = series.rolling(window=window, min_periods=window, center=False)
        columns[f"mean_{window}"] = rolling.mean()
        columns[f"std_{window}"] = rolling.std()
    return pd.DataFrame(columns)
