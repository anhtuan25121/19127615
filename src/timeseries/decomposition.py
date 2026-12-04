"""Time series decomposition (task T13, requirement A4).

Every method returns a new DataFrame with columns observed, trend, seasonal, resid.
The input series is never changed.

All methods are fitted on the series they receive, so each component may use
future values. Use the results for description only, not as forecasting features.
"""
import math

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.seasonal import STL, seasonal_decompose
from statsmodels.tsa.stattools import acf

from src.timeseries.stationarity import diagnostics

PERIOD = 365
STL_SEASONAL = 13  # LOESS window over yearly values of the same cycle position
MODELS = ("additive", "multiplicative")  # STL is additive


def _check_input(series):
    if series.isna().any():
        raise ValueError("Decomposition needs a series without missing values")


def _to_frame(result, series):
    return pd.DataFrame({"observed": series, "trend": result.trend,
                         "seasonal": result.seasonal, "resid": result.resid}, index=series.index)


def classical(series, model="additive", period=PERIOD):
    """Classical decomposition. Trend and residual stay NaN at both ends."""
    _check_input(series)
    if model not in MODELS:
        raise ValueError(f"Unknown model: {model}")
    if model == "multiplicative" and (series <= 0).any():
        raise ValueError("Multiplicative decomposition needs strictly positive values")
    result = seasonal_decompose(series, model=model, period=period,
                                two_sided=True, extrapolate_trend=0)
    return _to_frame(result, series)


def stl_trend_window(period=PERIOD, seasonal=STL_SEASONAL):
    """Smallest odd integer >= 1.5 * period / (1 - 1.5 / seasonal) (Cleveland et al., 1990)."""
    window = math.ceil(1.5 * period / (1 - 1.5 / seasonal))
    return window + 1 if window % 2 == 0 else window


def stl(series, period=PERIOD, seasonal=STL_SEASONAL, robust=True):
    """STL decomposition; trend and low-pass windows follow the standard rules."""
    _check_input(series)
    low_pass = period + 1 if period % 2 == 0 else period + 2
    result = STL(series, period=period, seasonal=seasonal,
                 trend=stl_trend_window(period, seasonal), low_pass=low_pass,
                 robust=robust).fit()
    return _to_frame(result, series)


def fitted_values(parts, model="additive"):
    """Trend and seasonal combined, without the residual (original units)."""
    if model == "multiplicative":
        return parts["trend"] * parts["seasonal"]
    return parts["trend"] + parts["seasonal"]


def reconstruction_gap(parts, model="additive"):
    """Largest |observed - (components including residual)| on valid rows."""
    if model == "multiplicative":
        rebuilt = fitted_values(parts, model) * parts["resid"]
    else:
        rebuilt = fitted_values(parts, model) + parts["resid"]
    return float((parts["observed"] - rebuilt).abs().max())  # NaN rows are skipped


def error_in_original_units(parts, model="additive"):
    """observed - fitted values. Equals resid for additive models and STL."""
    return parts["observed"] - fitted_values(parts, model)


def adjusted_series(parts, model="additive"):
    """Deseasonalized and detrended series (ratios for the multiplicative model)."""
    y = parts["observed"]
    if model == "multiplicative":
        columns = {"deseasonalized": y / parts["seasonal"], "detrended": y / parts["trend"]}
    else:
        columns = {"deseasonalized": y - parts["seasonal"], "detrended": y - parts["trend"]}
    return pd.DataFrame(columns, index=parts.index)


def common_index(series_dict):
    """Timestamps where every series has a value."""
    return pd.concat(series_dict, axis=1).dropna().index


def variance_ratio(error, observed):
    """Var(error) / Var(observed), both with ddof=1, on the timestamps of `error`."""
    return float(error.var() / observed.loc[error.index].var())


def residual_summary(errors, observed):
    """Compare errors (original units) of several methods on common timestamps.

    errors: dict name -> series. Returns one row per method.
    """
    index = common_index(errors)
    rows = {}
    for name, error in errors.items():
        values = error.loc[index]
        info = diagnostics(values)
        rows[name] = {
            "n": len(values),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "variance_ratio": variance_ratio(values, observed),
            "rmse": float(np.sqrt((values ** 2).mean())),
            "max_abs_error": float(values.abs().max()),
            "acf_lag1": info["acf_lag1"],
            "acf_lag7": float(acf(values, nlags=7, fft=True)[7]),
            "acf_lag365": info["acf_lag365"],
            "month_r2": info["month_r2"],
            "monthly_std_ratio": info["monthly_std_ratio"],
        }
    return pd.DataFrame(rows).T.astype({"n": int})


def ljung_box(errors, lags=(10, 30)):
    """Ljung-Box p-values on the common (regularly spaced) interval."""
    index = common_index(errors)
    rows = {}
    for name, error in errors.items():
        table = acorr_ljungbox(error.loc[index], lags=list(lags), return_df=True)
        rows[name] = {f"{column}_lag{lag}": float(table.loc[lag, key])
                      for lag in lags for column, key in (("Q", "lb_stat"), ("p", "lb_pvalue"))}
    return pd.DataFrame(rows).T
