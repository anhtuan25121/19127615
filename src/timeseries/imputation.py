"""Missing-value imputation experiment (task T11, requirement A2).

Every method takes a Series with NaN gaps and returns a new Series in which the
observed values are unchanged. Time is measured by position, which equals days
because the series is a complete daily series.

Only forward fill is causal. The other methods use observations after the gap,
so they must NOT be used to build forecasting features.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from statsmodels.stats.diagnostic import acorr_ljungbox

from src import config


def make_mcar_mask(n, fraction=0.05, seed=config.SEED):
    """Boolean mask with round(fraction * n) True values, chosen at random.

    MCAR: positions are drawn without replacement and without looking at the
    values. The first and last positions are never masked, so that every method
    has an observed value on both sides of every gap.
    """
    count = int(round(fraction * n))
    if not 0 < count <= n - 2:
        raise ValueError("Invalid number of positions to mask")
    chosen = np.random.default_rng(seed).choice(np.arange(1, n - 1), size=count,
                                                replace=False)
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask


def _split(series):
    """Positions and values of observed points, and positions of the gaps."""
    values = series.to_numpy(dtype=float)
    missing = np.isnan(values)
    positions = np.arange(len(values))
    return positions[~missing], values[~missing], positions[missing]


def _fill(series, gap_positions, estimates):
    result = series.astype(float).copy()
    result.iloc[gap_positions] = estimates
    return result


def forward_fill(series):
    """Repeat the last observed value (causal)."""
    return series.ffill()


def linear(series):
    """Straight line between the nearest observations on both sides."""
    x, y, gaps = _split(series)
    inside = gaps[(gaps > x[0]) & (gaps < x[-1])]
    return _fill(series, inside, np.interp(inside, x, y))


def local_polynomial(series, degree):
    """Polynomial of the given degree through degree+1 nearby observations.

    The nearest observation before and after the gap are always used. The other
    degree-1 points are the observations closest in time to the missing day;
    when two are equally close, the earlier one is taken.
    """
    x, y, gaps = _split(series)
    result = series.astype(float).copy()
    for t in gaps:
        right = np.searchsorted(x, t)  # index of first observation after t
        if right == 0 or right == len(x):
            continue  # no observation on one side: leave it missing
        chosen = [right - 1, right]
        candidates = [i for i in range(right - degree - 1, right + degree + 1)
                      if 0 <= i < len(x) and i not in chosen]
        candidates.sort(key=lambda i: (abs(x[i] - t), x[i]))
        chosen += candidates[:degree - 1]
        # Centre time at t: the estimate is then the constant coefficient.
        coefficients = np.polyfit(x[chosen] - t, y[chosen], degree)
        result.iloc[t] = coefficients[-1]
    return result


def cubic_spline(series):
    """One cubic spline (C2, 'not-a-knot' ends) through all observations."""
    x, y, gaps = _split(series)
    inside = gaps[(gaps > x[0]) & (gaps < x[-1])]
    spline = CubicSpline(x, y, bc_type="not-a-knot", extrapolate=False)
    return _fill(series, inside, spline(inside))


METHODS = {
    "Forward fill": forward_fill,
    "Linear": linear,
    "Polynomial (order 2)": lambda s: local_polynomial(s, 2),
    "Polynomial (order 3)": lambda s: local_polynomial(s, 3),
    "Cubic spline": cubic_spline,
}


def impute_all(truth, mask):
    """Apply every method to the same masked copy of the series."""
    masked = truth.astype(float).copy()
    masked[mask] = np.nan
    return masked, pd.DataFrame({name: method(masked) for name, method in METHODS.items()})


def evaluate(truth, imputed, mask):
    """MAE, RMSE and errors on masked positions that EVERY method recovered.

    imputed is a DataFrame with one column per method.
    Returns (metrics table, errors = imputed - truth in chronological order).
    """
    mask = pd.Series(mask, index=truth.index)
    common = mask & imputed.notna().all(axis=1)
    if not common.any():
        raise ValueError("No masked position was recovered by all methods")
    errors = imputed[common].sub(truth[common], axis=0)
    metrics = pd.DataFrame({
        "MAE": errors.abs().mean(),
        "RMSE": np.sqrt((errors ** 2).mean()),
        "bias": errors.mean(),
        "max_abs_error": errors.abs().max(),
        "evaluated": int(common.sum()),
        "remaining_missing": imputed.isna().sum(),
    })
    return metrics.loc[imputed.columns], errors


def ljung_box(errors, lags=(5, 10, 20)):
    """Ljung-Box test per method on errors kept in chronological order.

    A "lag" here means the k-th previous MASKED error, not k days earlier.
    """
    rows = []
    for name in errors.columns:
        result = acorr_ljungbox(errors[name].to_numpy(), lags=list(lags), return_df=True)
        for lag, row in result.iterrows():
            rows.append({"method": name, "lag": int(lag),
                         "Q": float(row["lb_stat"]), "p_value": float(row["lb_pvalue"])})
    return pd.DataFrame(rows)


def sensitivity(truth, seeds, fraction=0.05):
    """RMSE of every method for several masks. Rows = seeds."""
    rows = {}
    for seed in seeds:
        mask = make_mcar_mask(len(truth), fraction, seed)
        _, imputed = impute_all(truth, mask)
        rows[seed] = evaluate(truth, imputed, mask)[0]["RMSE"]
    table = pd.DataFrame(rows).T
    table.index.name = "seed"
    return table
