"""Anomaly detection for the daily temperature series (task T15, requirement A6).

Three methods: Z-score on a deseasonalized series, Isolation Forest on trailing
windows, and modified Z-score (median and MAD) on STL residuals.

Statistics and models are fitted on the series they receive. On the full series
the results are retrospective: do not use them as forecasting features.
There are no true anomaly labels, so a flag means "unusual", not "wrong".
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src import config

Z_THRESHOLD = 3.0
MZ_THRESHOLD = 3.5
MZ_CONSTANT = 0.67448975  # 0.75 quantile of N(0, 1): MAD / constant estimates sigma
WINDOW = 7
CONTAMINATION = 0.01
N_ESTIMATORS = 100


def _check_series(series):
    if series.isna().any():
        raise ValueError("The series has missing values")


def z_scores(series):
    """(x - mean) / std, with the sample standard deviation (ddof=1)."""
    _check_series(series)
    std = series.std(ddof=1)
    if np.isclose(std, 0):
        raise ValueError("Standard deviation is zero: Z-scores are undefined")
    return (series - series.mean()) / std


def median_mad(series):
    """Median and MAD = median(|x - median|), not rescaled."""
    _check_series(series)
    median = float(series.median())
    return median, float((series - median).abs().median())


def modified_z_scores(series):
    median, mad = median_mad(series)
    if np.isclose(mad, 0):
        raise ValueError("MAD is zero: modified Z-scores are undefined")
    return MZ_CONSTANT * (series - median) / mad


def flag(scores, threshold):
    """True where |score| is strictly above the threshold (both directions)."""
    return scores.abs() > threshold


def z_limits(series, threshold=Z_THRESHOLD):
    """(lower, upper) limits in the units of the series."""
    mean, std = series.mean(), series.std(ddof=1)
    return float(mean - threshold * std), float(mean + threshold * std)


def mad_limits(series, threshold=MZ_THRESHOLD):
    median, mad = median_mad(series)
    half_width = threshold * mad / MZ_CONSTANT
    return median - half_width, median + half_width


def window_matrix(series, window=WINDOW):
    """One row per trailing window t-window+1 .. t, indexed by the end date t.

    Columns go from the oldest value (lag window-1) to the value of day t (lag 0).
    The first window-1 dates have no full window and are left out.
    """
    _check_series(series)
    columns = {f"lag_{lag}": series.shift(lag) for lag in range(window - 1, -1, -1)}
    return pd.DataFrame(columns, index=series.index).iloc[window - 1:]


def isolation_forest(windows, contamination=CONTAMINATION, n_estimators=N_ESTIMATORS,
                     seed=config.SEED):
    """Fit on all rows of `windows` and score the same rows.

    score is the anomaly score of the paper, in (0, 1], higher = more unusual
    (sklearn's score_samples with the sign flipped). Returns (table with columns
    score and flag, score threshold implied by the contamination).
    """
    model = IsolationForest(n_estimators=n_estimators, contamination=contamination,
                            random_state=seed)
    model.fit(windows)
    table = pd.DataFrame({"score": -model.score_samples(windows),
                          "flag": model.predict(windows) == -1}, index=windows.index)
    return table, float(-model.offset_)


def jaccard(first, second):
    """|A and B| / |A or B| for two boolean series on the same dates.

    NaN when both sets are empty (the ratio is 0/0).
    """
    if not first.index.equals(second.index):
        raise ValueError("Both flag series must use the same dates")
    union = int((first | second).sum())
    return float((first & second).sum() / union) if union else float("nan")


def common_flags(flags):
    """dict name -> boolean series, restricted to the dates all methods cover."""
    return pd.concat(flags, axis=1, join="inner").astype(bool)


def pairwise(table, measure):
    """Square table of `measure(column_a, column_b)` for the flag columns."""
    return pd.DataFrame([[measure(table[a], table[b]) for b in table] for a in table],
                        index=table.columns, columns=table.columns)


def vote_counts(table):
    """Number of dates flagged by 0, 1, ... all methods."""
    votes = table.sum(axis=1)
    return votes.value_counts().reindex(range(table.shape[1] + 1), fill_value=0)
