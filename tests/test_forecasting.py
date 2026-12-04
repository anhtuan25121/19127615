"""Unit and leakage tests for src/timeseries/forecasting.py with small synthetic data."""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import forecasting as fc

SMALL = {"n_estimators": 5, "max_depth": 4, "min_samples_leaf": 3, "max_features": 1 / 3}


@pytest.fixture(scope="module")
def series():
    index = pd.date_range("2021-01-01", periods=600)
    rng = np.random.default_rng(42)
    season = 25 + 8 * np.sin(2 * np.pi * np.arange(600) / 365.25)
    return pd.Series((season + rng.normal(0, 1.5, 600)).round(2), index=index, name="T2M")


@pytest.fixture(scope="module")
def split(series):
    return fc.chronological_split(series.index)


def run_selection(values, split):
    history = values.loc[:split["validation"][-1]]
    return fc.select_model(history, split, candidate_params=[SMALL, {**SMALL, "max_depth": 2}],
                           base_params=SMALL)


def test_split_is_chronological_and_disjoint(series, split):
    train, val, test = split["train"], split["validation"], split["test"]
    assert (len(train), len(val), len(test)) == (int(0.7 * 599), int(0.15 * 599), 599 - 419 - 89)
    assert train[0] == series.index[1] and test[-1] == series.index[-1]
    assert train[-1] + fc.ONE_DAY == val[0] and val[-1] + fc.ONE_DAY == test[0]


def test_lags_and_target_alignment(series, split):
    p = 3
    matrix = fc.build_matrix(series, p, split["train"][-1])
    X, y = fc.split_samples(series, matrix, split)["train"]
    origin = X.index[10]
    for k in range(1, p + 1):
        assert X.loc[origin, f"T2M_lag_{k}"] == series[origin - pd.Timedelta(days=k - 1)]
    assert y.loc[origin] == series[origin + fc.ONE_DAY]
    assert not any("target" in column for column in matrix.columns)
    assert "T2M" not in matrix.columns
    assert (fc.persistence(X) == series.loc[X.index].to_numpy()).all()


def test_samples_follow_target_dates_and_are_common(series, split):
    matrix = fc.build_matrix(series, 2, split["train"][-1])
    data = fc.split_samples(series, matrix, split)
    for name, (X, y) in data.items():
        assert (X.index + fc.ONE_DAY).isin(split[name]).all()
        assert X.notna().all().all() and y.notna().all()
    assert len(data["validation"][0]) == len(split["validation"])
    assert len(data["test"][0]) == len(split["test"])
    assert data["train"][0].index[0] == series.index[89]  # 90-day warm-up
    sets = fc.feature_sets(2)
    assert [len(sets[m]) for m in ("M1", "M2", "M3", "M4", "M5")] == [2, 6, 21, 22, 25]
    assert all(set(columns) <= set(matrix.columns) for columns in sets.values())


def test_lag_candidates_rule():
    table = pd.DataFrame({"pacf": [0.98, -0.2, 0.15, 0.05, 0.001, 0.4]}, index=range(1, 7))
    # |PACF| >= 0.5: lag 1; >= 0.1: lags 1-3; >= 1.96/sqrt(10000) = 0.0196: lags 1-4
    assert fc.lag_candidates(table, 10_000) == [1, 3, 4]


def test_metrics():
    assert fc.mae([1, 2, 3], [2, 2, 5]) == pytest.approx(1.0)
    assert fc.rmse([1, 2, 3], [2, 2, 5]) == pytest.approx(np.sqrt(5 / 3))
    assert fc.improvement_pct(2.0, 1.5) == pytest.approx(25.0)
    assert fc.improvement_pct(2.0, 2.5) == pytest.approx(-25.0)


def test_future_perturbation_after_training(series, split):
    """Changing days after a cutoff (after training) leaves earlier rows unchanged."""
    cutoff = split["validation"][20]
    changed = series.copy()
    changed[changed.index > cutoff] += 100
    before = fc.build_matrix(series, 4, split["train"][-1]).loc[:cutoff]
    after = fc.build_matrix(changed, 4, split["train"][-1]).loc[:cutoff]
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_prefix_consistency(series, split):
    cutoff = split["validation"][20]
    full = fc.build_matrix(series, 4, split["train"][-1]).loc[:cutoff]
    prefix = fc.build_matrix(series.loc[:cutoff], 4, split["train"][-1])
    pd.testing.assert_frame_equal(prefix, full, check_exact=False, rtol=1e-12)


def test_non_decomposition_columns_are_causal_even_inside_training(series, split):
    cutoff = split["train"][100]
    changed = series.copy()
    changed[changed.index > cutoff] += 100
    columns = fc.feature_sets(4)["M4"]
    before = fc.build_matrix(series, 4, split["train"][-1]).loc[:cutoff, columns]
    after = fc.build_matrix(changed, 4, split["train"][-1]).loc[:cutoff, columns]
    pd.testing.assert_frame_equal(before, after, check_exact=True)


def test_seasonal_profile_uses_training_only(series, split):
    train_end = split["train"][-1]
    changed = series.copy()
    changed[changed.index > train_end] += 100
    np.testing.assert_array_equal(fc.fit_seasonal_profile(series.loc[:train_end]),
                                  fc.fit_seasonal_profile(changed.loc[:train_end]))
    parts = fc.causal_decomposition(series, fc.fit_seasonal_profile(series.loc[:train_end]))
    np.testing.assert_allclose(parts.sum(axis=1, skipna=False).dropna(), series.iloc[29:])


def test_selection_ignores_test_values_and_pacf_uses_training(series, split):
    original = series.copy()
    changed = series.copy()
    changed[changed.index >= split["test"][0]] = -500
    first, second = run_selection(series, split), run_selection(changed, split)
    assert first["p"] == second["p"] and first["final_params"] == second["final_params"]
    pd.testing.assert_frame_equal(first["pacf"], second["pacf"])
    pd.testing.assert_frame_equal(first["ablation"], second["ablation"])
    fixed = fc.build_matrix(series, first["p"], first["train_end"]).iloc[[200, 300]]
    columns = fc.feature_sets(first["p"])[first["best_set"]]
    np.testing.assert_array_equal(first["final_model"].predict(fixed[columns]),
                                  second["final_model"].predict(fixed[columns]))
    pd.testing.assert_frame_equal(first["pacf"], fc.pacf_table(series.loc[:split["train"][-1]]))
    pd.testing.assert_series_equal(series, original)


def test_selection_refuses_test_data(series, split):
    with pytest.raises(ValueError):
        fc.select_model(series, split)


def test_forest_is_reproducible(series, split):
    data = fc.split_samples(series, fc.build_matrix(series, 2, split["train"][-1]), split)
    X, y = data["train"]
    first = fc.fit_forest(X, y, SMALL).predict(data["test"][0])
    second = fc.fit_forest(X, y, SMALL).predict(data["test"][0])
    np.testing.assert_array_equal(first, second)
