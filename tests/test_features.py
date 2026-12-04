"""Unit and leakage tests for src/timeseries/features.py with synthetic series."""
import re

import numpy as np
import pandas as pd
import pytest
from scipy.stats import skew

from src import config
from src.timeseries import features as ft


@pytest.fixture
def series():
    index = pd.date_range("2023-01-01", periods=500)
    values = np.random.default_rng(42).normal(25, 7, 500).round(2)
    return pd.Series(values, index=index, name="T2M")


def test_cyclical_encoding_values_and_unit_circle(series):
    frame = ft.calendar_features(series.index)
    assert ((frame >= -1) & (frame <= 1)).all().all()
    for prefix in ("day_of_week", "month"):
        np.testing.assert_allclose(frame[f"{prefix}_sin"] ** 2 + frame[f"{prefix}_cos"] ** 2, 1)
    monday = frame.loc["2023-01-02"]  # a Monday in January: both indexes are 0
    assert monday["day_of_week_sin"] == 0 and monday["day_of_week_cos"] == 1
    assert monday["month_sin"] == 0 and monday["month_cos"] == 1
    assert frame.loc["2023-04-01", "month_sin"] == pytest.approx(1)  # April = 3 of 12


@pytest.mark.parametrize("period", [7, 12])
def test_wraparound_neighbours_are_adjacent(period):
    points = np.column_stack(ft.cyclical_encode(np.arange(period), period))
    steps = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
    # Every step has the same length, including last -> first.
    np.testing.assert_allclose(steps, 2 * np.sin(np.pi / period))


def test_holiday_indicator(series):
    names = ft.holiday_names(series.index)
    frame = ft.build_features(series)
    assert names["2023-01-26"] == "Republic Day" and names["2023-08-15"] == "Independence Day"
    assert names["2023-01-27"] == ""
    assert frame.loc["2023-01-26", "is_holiday"] == 1 and frame.loc["2023-01-27", "is_holiday"] == 0
    assert (frame["is_holiday"] == (names != "")).all()
    assert set(frame["is_holiday"]) == {0, 1}


def test_rolling_values_match_direct_calculation(series):
    frame = ft.rolling_features(series)
    row = 200
    for window in ft.WINDOWS:
        values = series.to_numpy()[row - window + 1:row + 1]  # includes day t
        expected = {"mean": values.mean(), "std": values.std(ddof=1), "min": values.min(),
                    "max": values.max(), "skew": skew(values, bias=False)}
        for stat, value in expected.items():
            assert frame[f"T2M_{stat}_{window}"].iloc[row] == pytest.approx(value, abs=1e-9)


def test_warm_up_missing_values(series):
    frame = ft.rolling_features(series)
    for window in ft.WINDOWS:
        for stat in ft.ROLLING_STATS:
            column = frame[f"T2M_{stat}_{window}"]
            assert column.isna().sum() == window - 1
            assert column.iloc[window - 1:].notna().all()


def test_undefined_skew_stays_missing():
    index = pd.date_range("2023-01-01", periods=10)
    flat = pd.Series([1.0, 2.0, 9.0] + [5.0] * 7, index=index, name="T2M")
    frame = ft.rolling_features(flat, windows=(7,))
    assert np.isnan(frame["T2M_skew_7"].iloc[-1])  # constant window, not zero
    assert frame["T2M_std_7"].iloc[-1] == pytest.approx(0, abs=1e-6)


def test_matrix_shape_columns_and_original_preserved(series):
    original = series.copy()
    frame = ft.build_features(series)
    assert frame.shape == (500, 20)
    assert frame.index.equals(series.index)
    assert "T2M" not in frame and "target_next_day" not in frame and "holiday_name" not in frame
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes)
    pd.testing.assert_series_equal(series, original)


def test_target_alignment(series):
    target = ft.next_day_target(series)
    assert target.name == "target_next_day"
    assert target.iloc[10] == series.iloc[11]
    assert np.isnan(target.iloc[-1]) and target.isna().sum() == 1


@pytest.mark.parametrize("cutoff", [100, 250, 400])
def test_future_values_do_not_change_features(series, cutoff):
    date = series.index[cutoff]
    changed = series.copy()
    changed[changed.index > date] = changed[changed.index > date] * -3 + 1000
    assert not changed.equals(series)
    before = ft.build_features(series).loc[:date]
    after = ft.build_features(changed).loc[:date]
    pd.testing.assert_frame_equal(before, after, check_exact=True)


@pytest.mark.parametrize("cutoff", [100, 250, 400])
def test_prefix_consistency(series, cutoff):
    full = ft.build_features(series).iloc[:cutoff]
    prefix = ft.build_features(series.iloc[:cutoff])
    pd.testing.assert_frame_equal(full, prefix, check_exact=True)


def test_leakage_check_would_catch_a_centered_window(series):
    """Guard against a test that can never fail."""
    changed = series.copy()
    changed.iloc[251:] += 100
    centered = series.rolling(7, center=True).mean().iloc[:251]
    centered_changed = changed.rolling(7, center=True).mean().iloc[:251]
    assert not centered.equals(centered_changed)


def test_incomplete_series_is_rejected(series):
    with pytest.raises(ValueError):
        ft.build_features(series.drop(series.index[10]))  # a skipped day
    broken = series.copy()
    broken.iloc[10] = np.nan
    with pytest.raises(ValueError):
        ft.build_features(broken)


def test_saved_features_round_trip(series, tmp_path):
    frame = ft.build_features(series)
    path = ft.save_features(frame, tmp_path / "features.parquet")
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame, check_freq=False)


def test_every_toc_chapter_has_a_source_file():
    book = config.PROJECT_ROOT / "book"
    chapters = re.findall(r"file:\s*(\S+)", (book / "_toc.yml").read_text(encoding="utf-8"))
    assert chapters
    for chapter in chapters:
        assert any((book / f"{chapter}{suffix}").is_file() for suffix in (".ipynb", ".md")), chapter
