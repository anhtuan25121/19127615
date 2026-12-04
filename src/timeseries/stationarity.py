"""Stationarity tests and transformations (task T12, requirement A3).

All functions return new objects; the input series is never changed.

Null hypotheses (do not mix them up):
    ADF, PP : the series has a unit root.
    KPSS    : the series is stationary around a constant ("c") or a trend ("ct").
"""
import warnings

import numpy as np
import pandas as pd
from arch.unitroot import PhillipsPerron
from scipy import stats
from statsmodels.tools.sm_exceptions import InterpolationWarning
from statsmodels.tsa.stattools import acf, adfuller, kpss

ALPHA = 0.05


# ---------------------------------------------------------------- transformations
def first_difference(series):
    """y_t - y_(t-1). The first value becomes NaN."""
    return series - series.shift(1)


def second_difference(series):
    """y_t - 2*y_(t-1) + y_(t-2). The first two values become NaN."""
    return series - 2 * series.shift(1) + series.shift(2)


def seasonal_difference(series, period=365):
    """y_t - y_(t-period). The first `period` values become NaN."""
    return series - series.shift(period)


def _require_positive(series):
    if series.isna().any() or (series <= 0).any():
        raise ValueError("Log and Box-Cox need strictly positive, non-missing values")


def log_transform(series):
    _require_positive(series)
    return np.log(series)


def box_cox(series):
    """Box-Cox with lambda estimated by maximum likelihood.

    Returns (transformed series, lambda, 95% confidence interval of lambda).
    Here lambda uses the whole series (descriptive). For forecasting it must be
    estimated on the training data only.
    """
    _require_positive(series)
    values, lam, interval = stats.boxcox(series.to_numpy(), alpha=ALPHA)
    transformed = pd.Series(values, index=series.index, name=series.name)
    return transformed, float(lam), (float(interval[0]), float(interval[1]))


# ---------------------------------------------------------------- tests
def format_p(p_value, bound=None):
    """Text for a p-value. bound is '>' or '<' when the table limit was hit."""
    if bound:
        return f"{bound} {p_value:.2f}"
    return "< 0.0001" if p_value < 1e-4 else f"{p_value:.4f}"


def _row(test, null, statistic, p_value, lags, nobs, critical, bound=None):
    # With a bounded p-value the decision still holds: '> 0.10' cannot be < 0.05.
    reject = bool(p_value < ALPHA)
    return {
        "test": test, "H0": null, "statistic": float(statistic),
        "p_value": float(p_value), "p_bound": bound or "",
        "p_report": format_p(p_value, bound), "lags": int(lags), "nobs": int(nobs),
        "crit_1%": float(critical["1%"]), "crit_5%": float(critical["5%"]),
        "crit_10%": float(critical["10%"]), "reject_H0": reject,
        "decision": "reject H0" if reject else "fail to reject H0",
    }


def adf_test(series, regression="c"):
    """Augmented Dickey-Fuller, number of lagged differences chosen by AIC."""
    stat, p, lags, nobs, critical, _ = adfuller(
        series, regression=regression, autolag="AIC", result_object=False)
    return _row("ADF", "unit root", stat, p, lags, nobs, critical)


def kpss_test(series, regression="c", nlags="auto"):
    """KPSS. p-values outside the table (0.01 to 0.10) are marked as bounds."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stat, p, lags, critical = kpss(series, regression=regression, nlags=nlags,
                                       result_object=False)
    bound = None
    for warning in caught:
        if issubclass(warning.category, InterpolationWarning):
            bound = ">" if p >= 0.10 else "<"  # recorded and reported, not hidden
        else:
            warnings.warn_explicit(warning.message, warning.category,
                                   warning.filename, warning.lineno)
    null = "level stationary" if regression == "c" else "trend stationary"
    return _row("KPSS", null, stat, p, lags, len(series), critical, bound)


def pp_test(series, regression="c"):
    """Phillips-Perron (tau statistic), Newey-West bandwidth chosen by arch."""
    result = PhillipsPerron(series, trend=regression, test_type="tau")
    return _row("PP", "unit root", result.stat, result.pvalue, result.lags,
                result.nobs, result.critical_values)


def run_tests(series, regression="c"):
    """The three tests on the non-missing values, one row per test."""
    values = series.dropna()
    rows = [adf_test(values, regression), kpss_test(values, regression),
            pp_test(values, regression)]
    return pd.DataFrame(rows).set_index("test")


def combine(adf_reject, kpss_reject, pp_reject):
    """Joint reading of the three decisions. Never claims proof."""
    if adf_reject != pp_reject:
        return "mixed: ADF and PP disagree"
    if adf_reject and not kpss_reject:
        return "unit root rejected, KPSS stationarity not rejected"
    if not adf_reject and kpss_reject:
        return "evidence of non-stationarity"
    if adf_reject and kpss_reject:
        return "conflict: unit root and stationarity both rejected"
    return "inconclusive: neither null rejected"


def combined_reading(table):
    reject = table["reject_H0"]
    return combine(reject["ADF"], reject["KPSS"], reject["PP"])


# ---------------------------------------------------------------- diagnostics
def diagnostics(series):
    """Unit-free hints about seasonality, variance and dependence left over."""
    values = series.dropna()
    correlations = acf(values, nlags=365, fft=True)
    by_month = values.groupby(values.index.month)
    within = ((values - by_month.transform("mean")) ** 2).sum()
    total = ((values - values.mean()) ** 2).sum()
    monthly_std = by_month.std()
    return {
        "n": len(values),
        "missing_introduced": int(series.isna().sum()),
        "std": float(values.std()),
        "acf_lag1": float(correlations[1]),
        "acf_lag365": float(correlations[365]),
        # share of variance explained by the 12 monthly means (seasonality left)
        "month_r2": float(1 - within / total),
        # largest / smallest monthly std (1 means equal spread in every month)
        "monthly_std_ratio": float(monthly_std.max() / monthly_std.min()),
    }
