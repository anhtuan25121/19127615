"""Unit tests for src/timeseries/imputation.py with small synthetic series."""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import imputation as imp


def make_series(values):
    values = np.asarray(values, dtype=float)
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values)))


def test_mask_is_reproducible_and_has_the_right_count():
    first = imp.make_mcar_mask(4018, 0.05, seed=42)
    assert np.array_equal(first, imp.make_mcar_mask(4018, 0.05, seed=42))
    assert not np.array_equal(first, imp.make_mcar_mask(4018, 0.05, seed=1))
    assert first.sum() == 201  # round(0.05 * 4018)
    assert not first[0] and not first[-1]


def test_all_methods_receive_the_same_mask_and_keep_observed_values():
    truth = make_series(np.sin(np.arange(200) / 10) * 10 + 20)
    original = truth.copy()
    mask = imp.make_mcar_mask(len(truth), 0.1)
    masked, imputed = imp.impute_all(truth, mask)
    assert np.array_equal(masked.isna().to_numpy(), mask)
    assert list(imputed.columns) == list(imp.METHODS)
    for name in imputed:
        pd.testing.assert_series_equal(imputed[name][~mask], truth[~mask], check_names=False)
        assert imputed[name].notna().all()
    pd.testing.assert_series_equal(truth, original)  # ground truth untouched


def test_each_method_on_exact_shapes():
    line = make_series(2 * np.arange(10) + 1)
    quadratic = make_series(np.arange(10) ** 2)
    cubic = make_series(np.arange(10) ** 3)
    for truth in (line, quadratic, cubic):
        truth_gap = truth.copy()
        truth_gap.iloc[[4, 5]] = np.nan
        if truth is line:
            np.testing.assert_allclose(imp.linear(truth_gap), truth)
            assert imp.forward_fill(truth_gap).iloc[5] == truth.iloc[3]
        if truth is not cubic:
            np.testing.assert_allclose(imp.local_polynomial(truth_gap, 2), truth)
        np.testing.assert_allclose(imp.local_polynomial(truth_gap, 3), truth)
        np.testing.assert_allclose(imp.cubic_spline(truth_gap), truth)


def test_polynomial_neighbours_prefer_the_earlier_point_on_ties():
    series = make_series([0, 10, np.nan, 20, 99, 99])
    # degree 2 uses positions 1, 3 and (tie between 0 and 4) position 0
    expected = np.polyval(np.polyfit([0, 1, 3], [0, 10, 20], 2), 2)
    assert imp.local_polynomial(series, 2).iloc[2] == pytest.approx(expected)


def test_mae_rmse_use_masked_positions_only():
    truth = make_series([1, 2, 3, 4, 5])
    mask = np.array([False, True, False, True, False])
    imputed = pd.DataFrame({"m": [100.0, 3.0, 100.0, 1.0, 100.0]}, index=truth.index)
    metrics, errors = imp.evaluate(truth, imputed, mask)
    assert list(errors["m"]) == [1.0, -3.0]
    assert metrics.loc["m", "MAE"] == 2.0
    assert metrics.loc["m", "RMSE"] == pytest.approx(np.sqrt(5))
    assert metrics.loc["m", "evaluated"] == 2


def test_remaining_missing_is_reported_and_subset_is_common():
    truth = make_series([1, 2, 3, 4, 5])
    mask = np.array([True, False, True, False, False])
    imputed = pd.DataFrame({"a": truth, "b": truth.copy()})
    imputed.iloc[0, 1] = np.nan  # method b cannot recover the first position
    metrics, errors = imp.evaluate(truth, imputed, mask)
    assert metrics.loc["b", "remaining_missing"] == 1
    assert list(metrics["evaluated"]) == [1, 1]
    assert len(errors) == 1


def test_boundary_gap_is_left_missing_not_extrapolated():
    series = make_series([np.nan, 1, 2, 3, 4, np.nan])
    for name in ("Linear", "Polynomial (order 2)", "Polynomial (order 3)", "Cubic spline"):
        result = imp.METHODS[name](series)
        assert np.isnan(result.iloc[0]) and np.isnan(result.iloc[-1])


def test_ljung_box_returns_one_row_per_method_and_lag():
    errors = pd.DataFrame(np.random.default_rng(0).normal(size=(100, 2)), columns=["a", "b"])
    table = imp.ljung_box(errors, lags=(5, 10))
    assert len(table) == 4
    assert table["p_value"].between(0, 1).all()
