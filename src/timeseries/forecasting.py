"""One-day-ahead temperature forecasting with Random Forest (task T16, requirement A7).

At the end of day t (forecast origin), predict T2M on day t+1 (target date).
Rows of every matrix are indexed by the origin t; splits are defined by the
target date t+1.

select_model() receives observations up to the end of validation only, so the
test period cannot influence any choice.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src import config
from src.timeseries import eda
from src.timeseries import features as ft

ONE_DAY = pd.Timedelta(days=1)
TRAIN_FRACTION, VAL_FRACTION = 0.70, 0.15  # test takes the remainder
PACF_STRONG, PACF_PRACTICAL = 0.50, 0.10
HARMONICS, TREND_WINDOW = 3, 30  # causal decomposition, fixed in advance

BASE_PARAMS = {"n_estimators": 200, "max_depth": None, "min_samples_leaf": 3, "max_features": 1 / 3}
CANDIDATE_PARAMS = [
    BASE_PARAMS,
    {**BASE_PARAMS, "n_estimators": 100},
    {**BASE_PARAMS, "min_samples_leaf": 1},
    {**BASE_PARAMS, "min_samples_leaf": 5},
    {**BASE_PARAMS, "max_depth": 16},
    {**BASE_PARAMS, "max_depth": 8},
    {**BASE_PARAMS, "max_depth": 8, "min_samples_leaf": 5},
    {**BASE_PARAMS, "max_features": 1.0},  # bagging: all features at every split
]


# ---------------------------------------------------------------- split and lags
def chronological_split(index):
    """Target dates of train, validation and test.

    The targets are every date except the first one. Train gets
    floor(0.70 n) of them, validation floor(0.15 n), test the rest.
    """
    targets = index[1:]
    n_train = int(TRAIN_FRACTION * len(targets))
    n_val = int(VAL_FRACTION * len(targets))
    return {"train": targets[:n_train], "validation": targets[n_train:n_train + n_val],
            "test": targets[n_train + n_val:]}


def pacf_table(train_series):
    """PACF of the training observations up to max_lag(n_train) (formula of A1)."""
    return eda.correlation_table(train_series, eda.max_lag(len(train_series)))


def lag_candidates(table, n_train):
    """Candidate numbers of lags from the training PACF.

    For each threshold, p = length of the unbroken run of lags 1, 2, ... whose
    |PACF| reaches it: 0.50 (dominant), 0.10 (practical), 1.96/sqrt(n)
    (significant). Distant isolated lags are ignored on purpose.
    """
    magnitude = table["pacf"].abs().to_numpy()
    candidates = []
    for threshold in (PACF_STRONG, PACF_PRACTICAL, 1.96 / np.sqrt(n_train)):
        below = np.flatnonzero(magnitude < threshold)
        run = int(below[0]) if below.size else len(magnitude)
        candidates.append(max(run, 1))
    return sorted(set(candidates))


# ---------------------------------------------------------------- features
def lag_features(series, p):
    """T2M_lag_k = value k days before the target: lag 1 is y_t, lag p is y_(t-p+1)."""
    return pd.DataFrame({f"T2M_lag_{k}": series.shift(k - 1) for k in range(1, p + 1)},
                        index=series.index)


def _harmonic_design(index, harmonics=HARMONICS):
    angle = 2 * np.pi * (index.day_of_year.to_numpy() - 1) / 365.25
    columns = [np.ones(len(index))]
    for k in range(1, harmonics + 1):
        columns += [np.sin(k * angle), np.cos(k * angle)]
    return np.column_stack(columns)


def fit_seasonal_profile(train_series):
    """Least-squares annual harmonics. Fit on training observations only."""
    coefficients, *_ = np.linalg.lstsq(_harmonic_design(train_series.index),
                                       train_series.to_numpy(), rcond=None)
    return coefficients


def causal_decomposition(series, coefficients, trend_window=TREND_WINDOW):
    """y_t = seasonal_t + trend_t + resid_t without using later days.

    seasonal: training harmonic profile (depends only on the calendar date);
    trend: trailing mean of (y - seasonal); resid: what is left on day t.
    """
    seasonal = pd.Series(_harmonic_design(series.index) @ coefficients, index=series.index)
    anomaly = series - seasonal
    trend = anomaly.rolling(trend_window, min_periods=trend_window).mean()
    return pd.DataFrame({"decomp_seasonal": seasonal, "decomp_trend": trend,
                         "decomp_resid": anomaly - trend})


def build_matrix(series, p, train_end):
    """All candidate columns for every origin date (NaN during warm-up)."""
    profile = fit_seasonal_profile(series.loc[:train_end])
    return pd.concat([lag_features(series, p), ft.build_features(series),
                      causal_decomposition(series, profile)], axis=1)


def feature_sets(p):
    """Column names of each Random Forest configuration."""
    lags = [f"T2M_lag_{k}" for k in range(1, p + 1)]
    cyclical = ["day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos"]
    rolling = [f"T2M_{stat}_{w}" for w in ft.WINDOWS for stat in ft.ROLLING_STATS]
    m4 = lags + cyclical + rolling + ["is_holiday"]
    return {"M1": lags, "M2": lags + cyclical, "M3": lags + cyclical + rolling, "M4": m4,
            "M5": m4 + ["decomp_seasonal", "decomp_trend", "decomp_resid"]}


def split_samples(series, matrix, split):
    """name -> (X, y) with rows whose target date falls in that split.

    Rows with any missing column (warm-up) are dropped for every configuration
    alike, so all models are compared on the same timestamps.
    """
    target = ft.next_day_target(series)
    complete = matrix.notna().all(axis=1) & target.notna()
    samples = {}
    for name, dates in split.items():
        rows = complete & (matrix.index + ONE_DAY).isin(dates)
        samples[name] = (matrix[rows], target[rows])
    return samples


# ---------------------------------------------------------------- models and metrics
def persistence(matrix):
    """Forecast for day t+1 = observation of day t."""
    return matrix["T2M_lag_1"].to_numpy()


def fit_forest(X, y, params=BASE_PARAMS, seed=config.SEED):
    return RandomForestRegressor(random_state=seed, n_jobs=1, **params).fit(X, y)


def mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true, y_pred):
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def improvement_pct(baseline_rmse, model_rmse):
    """Positive = lower RMSE than the baseline."""
    return 100 * (baseline_rmse - model_rmse) / baseline_rmse


def best_row(table):
    """Lowest validation RMSE, then MAE, then fewer features / earlier row."""
    return table.sort_values(["val_rmse", "val_mae", "n_features"], kind="stable").index[0]


def _score(model, X, y):
    prediction = model.predict(X)
    return {"val_mae": mae(y, prediction), "val_rmse": rmse(y, prediction)}


def select_model(history, split, candidate_params=CANDIDATE_PARAMS, base_params=BASE_PARAMS):
    """Choose p, the feature set and hyperparameters on validation.

    history: observations up to the last validation target date, nothing later.
    Models are fitted on the training samples only and are not refitted.
    """
    if history.index[-1] != split["validation"][-1]:
        raise ValueError("history must end exactly at the end of validation")
    train_end = split["train"][-1]
    train_series = history.loc[:train_end]
    pacf_values = pacf_table(train_series)
    candidates = lag_candidates(pacf_values, len(train_series))
    known = {name: split[name] for name in ("train", "validation")}

    def samples_for(p):
        return split_samples(history, build_matrix(history, p, train_end), known)

    lag_rows = {}
    for p in candidates:
        data = samples_for(p)
        columns = feature_sets(p)["M1"]
        (X, y), (X_val, y_val) = data["train"], data["validation"]
        model = fit_forest(X[columns], y, base_params)
        lag_rows[p] = {"n_features": p, **_score(model, X_val[columns], y_val)}
    lag_table = pd.DataFrame(lag_rows).T
    p = int(best_row(lag_table))

    data = samples_for(p)
    (X, y), (X_val, y_val) = data["train"], data["validation"]
    models, ablation_rows = {}, {}
    for name, columns in feature_sets(p).items():
        models[name] = fit_forest(X[columns], y, base_params)
        ablation_rows[name] = {"n_features": len(columns),
                               **_score(models[name], X_val[columns], y_val)}
    ablation = pd.DataFrame(ablation_rows).T
    best_set = best_row(ablation)

    columns = feature_sets(p)[best_set]
    tuned, tuning_rows = [], []
    for params in candidate_params:
        tuned.append(fit_forest(X[columns], y, params))
        tuning_rows.append({**params, "n_features": len(columns),
                            **_score(tuned[-1], X_val[columns], y_val)})
    tuning = pd.DataFrame(tuning_rows)
    chosen = int(best_row(tuning))

    return {"p": p, "train_end": train_end, "pacf": pacf_values, "candidates": candidates,
            "lag_table": lag_table, "ablation": ablation, "models": models,
            "best_set": best_set, "tuning": tuning, "final_params": candidate_params[chosen],
            "final_model": tuned[chosen]}
