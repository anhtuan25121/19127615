"""Granger causality between daily weather variables (task T17, requirement A8).

"X Granger-causes Y" only means that past X improves the linear prediction of Y
beyond past Y (and beyond the other variables for the conditional test). It is
not physical causation.

Matrix orientation: rows = source X, columns = target Y.
This chapter is retrospective: transformations are fitted on the whole series.
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import InfeasibleTestError
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

from src.timeseries import forecasting as fc
from src.timeseries import stationarity as st

ALPHA = 0.05
MAX_LAG = 14
MAX_MONTH_R2 = 0.05  # monthly means may explain at most 5% of the variance
REPRESENTATIONS = ("level", "deseasonalized", "deseasonalized + diff 1")


# ---------------------------------------------------------------- representations
def deseasonalize(series):
    """Subtract 3 annual harmonics fitted on the whole series (retrospective)."""
    coefficients = fc.fit_seasonal_profile(series)
    seasonal = fc.causal_decomposition(series, coefficients)["decomp_seasonal"]
    return series - seasonal


def representations(series, use_log1p=False):
    """The candidate representations, from simplest to most processed."""
    if use_log1p:
        if (series < 0).any():
            raise ValueError("log1p needs non-negative values")
        series = np.log1p(series)
    anomaly = deseasonalize(series)
    return dict(zip(REPRESENTATIONS, (series, anomaly, anomaly.diff())))


def assess(series):
    """Stationarity tests and diagnostics of one representation."""
    tests = st.run_tests(series)
    info = st.diagnostics(series)
    row = {}
    for test in ("ADF", "KPSS", "PP"):
        row[f"{test}_stat"] = float(tests.loc[test, "statistic"])
        row[f"{test}_p"] = tests.loc[test, "p_report"]
    row["combined"] = st.combined_reading(tests)
    row.update({key: info[key] for key in
                ("n", "month_r2", "monthly_std_ratio", "acf_lag1", "acf_lag365")})
    # Fixed rule, decided before any Granger test.
    row["acceptable"] = bool(tests.loc["ADF", "reject_H0"] and tests.loc["PP", "reject_H0"]
                             and not tests.loc["KPSS", "reject_H0"]
                             and info["month_r2"] < MAX_MONTH_R2)
    return row


def choose_representation(assessment):
    """First acceptable representation in REPRESENTATIONS order, else None."""
    for name in REPRESENTATIONS:
        if assessment.loc[name, "acceptable"]:
            return name
    return None


def align(series_dict):
    """Common non-missing dates; fails if that would leave gaps between days."""
    frame = pd.concat(series_dict, axis=1).dropna()
    check_daily(frame)
    return frame


def check_daily(frame):
    if frame.isna().any().any():
        raise ValueError("Missing values remain")
    steps = frame.index.to_series().diff().dropna()
    if not (steps == pd.Timedelta(days=1)).all():
        raise ValueError("Dates must be unique, increasing and consecutive")


# ---------------------------------------------------------------- pairwise tests
def granger_pair(data, source, target, lag):
    """Nested-regression F test of H0: `source` does not Granger-cause `target`.

    statsmodels expects the columns in the order [response, candidate cause].
    A test that cannot be computed gets NaN values and a status message.
    effect = share of the restricted residual sum of squares removed by the
    lags of the source (partial R^2).
    """
    if source == target:
        raise ValueError("Self-causality is not tested")
    check_daily(data[[source, target]])
    row = {"source": source, "target": target, "lag": lag, "nobs": len(data) - lag,
           "F": np.nan, "df_num": np.nan, "df_den": np.nan, "p_raw": np.nan,
           "effect": np.nan, "status": "ok"}
    values = data[[target, source]].to_numpy(dtype=float)
    if np.isclose(values.std(axis=0), 0).any():
        row["status"] = "failed: constant series"
        return row
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            result = grangercausalitytests(values, maxlag=[lag])
        tests, (restricted, unrestricted, _) = result[lag]
        statistic, p_value, df_den, df_num = tests["ssr_ftest"]
    except (ValueError, np.linalg.LinAlgError, InfeasibleTestError) as error:
        row["status"] = f"failed: {type(error).__name__}"
        return row
    row.update(F=float(statistic), df_num=int(df_num), df_den=int(df_den), p_raw=float(p_value),
               effect=float((restricted.ssr - unrestricted.ssr) / restricted.ssr))
    return row


def adjust(p_values, method="fdr_bh"):
    """Adjusted p-values over the valid (non-NaN) tests only."""
    adjusted = pd.Series(np.nan, index=p_values.index)
    valid = p_values.notna()
    if valid.any():
        adjusted[valid] = multipletests(p_values[valid], alpha=ALPHA, method=method)[1]
    return adjusted


def pairwise_table(data, lag):
    """All ordered pairs of distinct variables with raw, BH and Holm p-values."""
    rows = [granger_pair(data, source, target, lag)
            for source in data.columns for target in data.columns if source != target]
    table = pd.DataFrame(rows)
    table["p_bh"] = adjust(table["p_raw"], "fdr_bh")
    table["p_holm"] = adjust(table["p_raw"], "holm")
    table["significant"] = table["p_bh"] < ALPHA  # False for failed tests
    return table


def matrix(table, column, variables):
    """Square matrix, rows = source, columns = target; NaN on the diagonal."""
    wide = table.pivot(index="source", columns="target", values=column)
    return wide.reindex(index=list(variables), columns=list(variables))


def edges(table, column="p_bh"):
    """(source, target) pairs below ALPHA. Failed tests never make an edge."""
    chosen = table[table[column] < ALPHA]
    return list(zip(chosen["source"], chosen["target"]))


def bidirectional(edge_list):
    present = set(edge_list)
    return sorted({tuple(sorted(edge)) for edge in present if edge[::-1] in present})


def degrees(edge_list, variables):
    return pd.DataFrame({"outgoing": [sum(s == v for s, _ in edge_list) for v in variables],
                         "incoming": [sum(t == v for _, t in edge_list) for v in variables]},
                        index=list(variables))


def robust_pvalue(data, source, target, lag):
    """Same hypothesis with a heteroskedasticity-robust (HC3) Wald F test."""
    columns = {f"{name}_lag{k}": data[name].shift(k)
               for name in (target, source) for k in range(1, lag + 1)}
    X = sm.add_constant(pd.DataFrame(columns).iloc[lag:])
    fit = sm.OLS(data[target].iloc[lag:], X).fit(cov_type="HC3")
    restrictions = np.zeros((lag, X.shape[1]))
    restrictions[np.arange(lag), np.arange(1 + lag, 1 + 2 * lag)] = 1  # source lags
    return float(np.squeeze(fit.f_test(restrictions).pvalue))


# ---------------------------------------------------------------- VAR
def lag_order_table(data, max_lag=MAX_LAG):
    """(criteria by lag, selected lag per criterion) of a VAR on all columns."""
    order = VAR(data.reset_index(drop=True)).select_order(max_lag)
    criteria = pd.DataFrame({name.upper(): order.ics[name] for name in ("aic", "bic", "hqic")})
    criteria.index.name = "lag"
    selected = {name.upper(): int(order.selected_orders[name]) for name in ("aic", "bic", "hqic")}
    return criteria, selected


def fit_var(data, lag):
    check_daily(data)
    return VAR(data.reset_index(drop=True)).fit(lag)


def var_diagnostics(result, whiteness_lags=28):
    """Stability, residual autocorrelation and conditioning of a fitted VAR."""
    whiteness = result.test_whiteness(nlags=whiteness_lags, adjusted=True)
    residual_corr = np.corrcoef(np.asarray(result.resid), rowvar=False)
    residual_acf1 = [pd.Series(column).autocorr(1) for column in np.asarray(result.resid).T]
    return {"lag": result.k_ar, "nobs": int(result.nobs), "stable": bool(result.is_stable()),
            "smallest_root_modulus": float(np.abs(result.roots).min()),
            "whiteness_lags": whiteness_lags,
            "whiteness_p": float(whiteness.pvalue),
            "max_abs_residual_acf1": float(np.max(np.abs(residual_acf1))),
            "residual_corr_condition": float(np.linalg.cond(residual_corr))}


def conditional_table(result, target, sources):
    """F test that all lags of one source are zero in the target equation,
    given the lags of every other variable in the VAR."""
    rows = []
    for source in sources:
        test = result.test_causality(caused=target, causing=source, kind="f")
        rows.append({"source": source, "target": target, "lag": result.k_ar,
                     "F": float(test.test_statistic), "df": str(test.df),
                     "p_raw": float(test.pvalue)})
    table = pd.DataFrame(rows)
    table["p_bh"] = adjust(table["p_raw"], "fdr_bh")
    table["significant"] = table["p_bh"] < ALPHA
    return table
