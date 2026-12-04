"""Unit tests for src/timeseries/granger.py.

The synthetic system only checks the calculations and the direction convention.
It says nothing about real weather.
"""
import numpy as np
import pandas as pd
import pytest

from src.timeseries import granger as gr


@pytest.fixture(scope="module")
def data():
    """x is noise, y follows yesterday's x, z is independent noise."""
    rng = np.random.default_rng(42)
    x, z = rng.normal(size=800), rng.normal(size=800)
    y = np.zeros(800)
    noise = rng.normal(scale=0.5, size=800)
    for t in range(1, 800):
        y[t] = 0.3 * y[t - 1] + 0.8 * x[t - 1] + noise[t]
    index = pd.date_range("2020-01-01", periods=800)
    return pd.DataFrame({"x": x, "y": y, "z": z}, index=index)


def test_direction_is_source_to_target(data):
    forward = gr.granger_pair(data, "x", "y", 2)
    backward = gr.granger_pair(data, "y", "x", 2)
    control = gr.granger_pair(data, "z", "y", 2)
    assert forward["p_raw"] < 1e-20 and forward["effect"] > 0.3
    assert backward["p_raw"] > 0.01 and control["p_raw"] > 0.01
    assert forward["nobs"] == 798 and forward["df_num"] == 2 and forward["df_den"] == 798 - 5


def test_pairwise_matches_manual_nested_f_test(data):
    lag = 2
    lagged = lambda name: np.column_stack([data[name].shift(k).to_numpy()[lag:] for k in (1, 2)])
    target = data["y"].to_numpy()[lag:]
    constant = np.ones((len(target), 1))

    def ssr(X):
        residual = target - X @ np.linalg.lstsq(X, target, rcond=None)[0]
        return residual @ residual

    restricted = ssr(np.hstack([constant, lagged("y")]))
    unrestricted = ssr(np.hstack([constant, lagged("y"), lagged("x")]))
    expected = ((restricted - unrestricted) / lag) / (unrestricted / (len(target) - 2 * lag - 1))
    assert gr.granger_pair(data, "x", "y", lag)["F"] == pytest.approx(expected)


def test_no_self_causality_and_matrix_orientation(data):
    table = gr.pairwise_table(data, 2)
    assert len(table) == 6 and not (table["source"] == table["target"]).any()
    p = gr.matrix(table, "p_raw", data.columns)
    assert p.shape == (3, 3) and np.isnan(np.diag(p)).all()
    assert p.loc["x", "y"] < 1e-20 < p.loc["y", "x"]
    assert ("x", "y") in gr.edges(table) and ("y", "x") not in gr.edges(table)
    with pytest.raises(ValueError):
        gr.granger_pair(data, "x", "x", 2)


def test_multiple_testing_correction():
    p = pd.Series([0.01, 0.02, 0.04, np.nan])
    bh = gr.adjust(p, "fdr_bh")
    holm = gr.adjust(p, "holm")
    np.testing.assert_allclose(bh.iloc[:3], [0.03, 0.03, 0.04])  # family of 3, not 4
    np.testing.assert_allclose(holm.iloc[:3], [0.03, 0.04, 0.04])
    assert np.isnan(bh.iloc[3]) and np.isnan(holm.iloc[3])


def test_edges_degrees_and_empty_graph():
    table = pd.DataFrame({"source": ["a", "b", "a"], "target": ["b", "a", "c"],
                          "p_bh": [0.01, 0.02, 0.9]})
    edge_list = gr.edges(table)
    assert edge_list == [("a", "b"), ("b", "a")]
    assert gr.bidirectional(edge_list) == [("a", "b")]
    assert list(gr.degrees(edge_list, "abc")["outgoing"]) == [1, 1, 0]
    empty = gr.edges(table.assign(p_bh=1.0))
    assert empty == [] and gr.bidirectional(empty) == []
    assert gr.degrees(empty, "abc").to_numpy().sum() == 0


def test_failed_tests_are_marked_not_invented(data):
    broken = data.assign(c=1.0)
    row = gr.granger_pair(broken, "c", "y", 2)
    assert row["status"].startswith("failed") and np.isnan(row["p_raw"])
    table = gr.pairwise_table(broken, 2)
    failed = table[table["status"] != "ok"]
    assert len(failed) == 6 and failed["p_bh"].isna().all() and not failed["significant"].any()
    assert not any("c" in edge for edge in gr.edges(table))


def test_alignment_and_missing_values(data):
    first = data["x"].diff()
    frame = gr.align({"x": first, "y": data["y"]})
    assert len(frame) == 799 and frame.index[0] == data.index[1]
    assert frame.loc[data.index[5], "y"] == data.loc[data.index[5], "y"]  # no shift
    gap = data["x"].copy()
    gap.iloc[100] = np.nan
    with pytest.raises(ValueError):
        gr.align({"x": gap, "y": data["y"]})  # would compress the time axis
    with pytest.raises(ValueError):
        gr.check_daily(data.iloc[::-1])
    with pytest.raises(ValueError):
        gr.granger_pair(data.drop(data.index[10]), "x", "y", 2)


def test_representations_preserve_original():
    index = pd.date_range("2018-01-01", periods=1500)
    rng = np.random.default_rng(0)
    season = 10 * np.sin(2 * np.pi * (index.day_of_year - 1) / 365.25)
    series = pd.Series(season + rng.normal(size=1500) + 20, index=index)
    original = series.copy()
    reps = gr.representations(series)
    assessment = pd.DataFrame({name: gr.assess(values) for name, values in reps.items()}).T
    assert not assessment.loc["level", "acceptable"]  # strong season
    assert gr.choose_representation(assessment) == "deseasonalized"
    assert gr.choose_representation(assessment.assign(acceptable=False)) is None
    pd.testing.assert_series_equal(series, original)
    with pytest.raises(ValueError):
        gr.representations(series - 100, use_log1p=True)


def test_conditional_test_removes_indirect_link():
    """x -> m -> y: pairwise sees x -> y, conditioning on m should not."""
    rng = np.random.default_rng(7)
    x = rng.normal(size=1500)
    m, y = np.zeros(1500), np.zeros(1500)
    for t in range(1, 1500):
        m[t] = 0.9 * x[t - 1] + 0.3 * rng.normal()
        y[t] = 0.9 * m[t - 1] + 0.3 * rng.normal()
    frame = pd.DataFrame({"x": x, "m": m, "y": y}, index=pd.date_range("2020-01-01", periods=1500))
    assert gr.granger_pair(frame, "x", "y", 2)["p_raw"] < 1e-20
    result = gr.fit_var(frame, 2)
    table = gr.conditional_table(result, "y", ["x", "m"]).set_index("source")
    assert table.loc["m", "p_raw"] < 1e-20 and table.loc["x", "p_raw"] > 0.01
    assert gr.var_diagnostics(result)["stable"]
