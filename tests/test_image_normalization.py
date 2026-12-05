"""Unit tests for src/image/normalization.py on tiny synthetic data (not real results)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.linear_model import LogisticRegression

from src.image import baseline as bl
from src.image import normalization as nm
from src.image import split as sp


def raw_matrix(n=20, pixels=6, seed=0):
    rng = np.random.default_rng(seed)
    raw = rng.integers(10, 200, (n, pixels * 3), dtype=np.uint8)
    raw[:, 2::3] //= 4  # a darker blue channel, so channels differ
    return raw


def test_n0_scaling_and_input_not_changed():
    raw = raw_matrix()
    before = raw.copy()
    X = nm.transform(raw, "N0")
    assert X.dtype == np.float32
    expected = raw.astype(np.float32)
    expected /= 255.0  # the arithmetic of bl.build_features
    np.testing.assert_array_equal(X, expected)
    np.testing.assert_array_equal(raw, before)


def test_fitted_statistics_match_numpy_with_ddof_zero():
    raw = raw_matrix()
    stats = nm.fit_stats(raw)
    assert (stats["min"], stats["max"]) == (raw.min(), raw.max())
    assert stats["mean"] == pytest.approx(raw.mean())
    assert stats["std"] == pytest.approx(raw.std(ddof=0))
    assert stats["std"] != pytest.approx(raw.std(ddof=1), rel=1e-9)
    pixels = raw.reshape(-1, 3)  # channel order R, G, B
    np.testing.assert_allclose(stats["channel_mean"], pixels.mean(axis=0))
    np.testing.assert_allclose(stats["channel_std"], pixels.std(axis=0))
    assert stats["channel_mean"][2] < stats["channel_mean"][0]


def test_min_max_ranges():
    raw = raw_matrix()
    stats = nm.fit_stats(raw)
    for method, low in (("N1", 0), ("N2", -1)):
        X = nm.transform(raw, method, stats)
        assert X.min() == pytest.approx(low) and X.max() == pytest.approx(1)
        assert nm.outside_range(X, method) == 0
    np.testing.assert_allclose(nm.transform(raw, "N2", stats),
                               2 * nm.transform(raw, "N1", stats) - 1, atol=1e-6)


def test_global_and_per_channel_z_score_differ():
    raw = raw_matrix()
    stats = nm.fit_stats(raw)
    z = nm.array_check(nm.transform(raw, "N3", stats))
    assert z["mean"] == pytest.approx(0, abs=1e-6) and z["std"] == pytest.approx(1, abs=1e-6)
    assert max(abs(m) for m in z["channel_mean"]) > 0.1  # global does not center channels
    c = nm.array_check(nm.transform(raw, "N4", stats))
    np.testing.assert_allclose(c["channel_mean"], 0, atol=1e-6)
    np.testing.assert_allclose(c["channel_std"], 1, atol=1e-6)
    assert c["non_finite"] == 0
    # not per column and not per image
    X = nm.transform(raw, "N3", stats)
    assert np.abs(X.mean(axis=0)).max() > 0.1 and np.abs(X.mean(axis=1)).max() > 0.01


def test_channel_order_in_transform():
    stats = {"channel_mean": [10.0, 20.0, 30.0], "channel_std": [1.0, 2.0, 5.0]}
    raw = np.array([[11, 24, 45, 12, 20, 30]], dtype=np.uint8)
    np.testing.assert_allclose(nm.transform(raw, "N4", stats), [[1, 2, 3, 2, 0, 0]])


@pytest.mark.parametrize("method,constant_maps_to", [("N1", 0), ("N2", -1), ("N3", 0), ("N4", 0)])
def test_zero_denominator_policy(method, constant_maps_to):
    constant = np.full((4, 6), 7, dtype=np.uint8)
    stats = nm.fit_stats(constant)
    X = nm.transform(constant, method, stats)
    assert np.isfinite(X).all() and (X == constant_maps_to).all()
    np.testing.assert_allclose(nm.inverse(X, method, stats), constant)
    other = nm.transform(np.full((1, 6), 9, dtype=np.uint8), method, stats)
    assert np.isfinite(other).all() and (other != constant_maps_to).all()  # not clipped


def test_one_constant_channel_only():
    raw = raw_matrix()
    raw[:, 1::3] = 50
    stats = nm.fit_stats(raw)
    assert stats["channel_std"][1] == 0
    X = nm.transform(raw, "N4", stats)
    assert np.isfinite(X).all() and (X[:, 1::3] == 0).all()


def test_non_finite_input_is_rejected():
    values = np.zeros((1, 3), dtype=np.float32)
    values[0, 1] = np.nan
    with pytest.raises(ValueError):
        nm.transform(values, "N0")
    with pytest.raises(ValueError):
        nm.channel_counts(values)


def test_values_outside_the_train_range_are_not_clipped():
    stats = nm.fit_stats(raw_matrix())
    new = np.array([[0, 255, 0, 255, 0, 255]], dtype=np.uint8)
    for method in ("N1", "N2"):
        X = nm.transform(new, method, stats)
        assert X.max() > 1 and X.min() < (0 if method == "N1" else -1)
        assert nm.outside_range(X, method) == 6
    assert nm.outside_range(X, "N3") is None


@pytest.mark.parametrize("method", nm.METHODS)
def test_inverse_recovers_raw_values(method):
    raw = raw_matrix()
    stats = nm.fit_stats(raw)
    back = nm.inverse(nm.transform(raw, method, stats), method, stats)
    np.testing.assert_allclose(back, raw, atol=1e-3)
    a, b = nm.affine(method, stats)
    np.testing.assert_allclose(nm.transform(raw, method, stats).reshape(-1, 3),
                               raw.reshape(-1, 3) * a + b, atol=1e-5)


def test_n0_equals_n1_when_train_covers_0_and_255():
    raw = raw_matrix()
    raw[0, 0], raw[0, 1] = 0, 255
    stats = nm.fit_stats(raw)
    np.testing.assert_array_equal(nm.transform(raw, "N0"), nm.transform(raw, "N1", stats))
    narrow = nm.fit_stats(raw_matrix())
    assert not np.array_equal(nm.transform(raw, "N0"), nm.transform(raw, "N1", narrow))


def test_summaries_from_histograms_match_numpy():
    raw = raw_matrix()
    stats = nm.fit_stats(raw)
    rows = nm.summarize_counts(nm.channel_counts(raw), "N4", stats)
    X = nm.transform(raw, "N4", stats).reshape(-1, 3)
    for row, data in zip(rows, [X.ravel(), X[:, 0], X[:, 1], X[:, 2]]):
        assert row["mean"] == pytest.approx(data.mean(), abs=1e-5)
        assert row["std"] == pytest.approx(data.std(), abs=1e-5)
        np.testing.assert_allclose([row[k] for k in ("q01", "q25", "q50", "q75", "q99")],
                                   np.percentile(data, [1, 25, 50, 75, 99]), atol=1e-5)
    assert nm.summarize_counts(nm.channel_counts(raw))[0]["max"] == raw.max()


def test_pixel_sampling_is_deterministic():
    positions = nm.sample_positions(5, n_pixels=6, per_image=4)
    np.testing.assert_array_equal(positions, nm.sample_positions(5, n_pixels=6, per_image=4))
    assert positions.shape == (5, 4) and all(len(set(row)) == 4 for row in positions.tolist())
    raw = raw_matrix(n=5)
    taken = nm.take_pixels(raw, positions)
    assert taken.shape == (20, 3)
    np.testing.assert_array_equal(taken[4], raw[1].reshape(-1, 3)[positions[1, 0]])


def test_ks_known_examples_and_p_format():
    assert nm.ks([1, 2, 3, 4], [1, 2, 3, 4]) == (0.0, 1.0)
    assert nm.ks([1, 2, 3, 4], [11, 12, 13, 14])[0] == 1
    assert nm.ks([1, 2, 3, 4], [3, 4, 5, 6])[0] == pytest.approx(0.5)
    # strictly increasing maps applied to both samples keep D
    a, b = np.arange(50.0), np.arange(50.0) * 1.3
    assert nm.ks(3 * a - 7, 3 * b - 7)[0] == nm.ks(a, b)[0]
    assert nm.format_p(0.0).startswith("<") and nm.format_p(0.25) == "0.25"


def test_global_scaling_acts_like_another_c():
    """k * x with C = 1 gives the model of x with C = k^2 (intercept not penalized)."""
    rng = np.random.default_rng(0)
    y = np.arange(150) % 3
    x = rng.normal(0, 0.4, (150, 4)) + np.eye(4)[y]
    options = {"solver": "lbfgs", "tol": 1e-10, "max_iter": 20000}
    scaled = LogisticRegression(C=1.0, **options).fit(2 * x - 1, y)  # like N2
    wider_c = LogisticRegression(C=4.0, **options).fit(x, y)
    np.testing.assert_allclose(scaled.predict_proba(2 * x - 1), wider_c.predict_proba(x), atol=1e-4)
    same_c = LogisticRegression(C=1.0, **options).fit(x, y)
    assert np.abs(same_c.predict_proba(x) - wider_c.predict_proba(x)).max() > 0.01


def toy_images(folder, splits=("train", "train", "val", "test")):
    colors = [(250, 10, 10), (10, 250, 10), (10, 10, 250)]
    rows = []
    for k in range(24):
        Image.new("RGB", (64, 64), colors[k // 4 % 3]).save(folder / f"{k}.png")
        rows.append({"path": f"{k}.png", "class_label": bl.LABELS[k // 4 % 3],
                     "split": splits[k % 4]})
    return pd.DataFrame(rows)


def train_stats(folder, table):
    return nm.fit_stats(nm.build_raw(table.loc[table["split"] == "train", "path"], root=folder))


def test_statistics_use_train_only_and_fit_does_not_read_test(tmp_path):
    table = toy_images(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    stats = train_stats(tmp_path, table)
    for name in table.loc[table["split"] != "train", "path"]:
        Image.new("RGB", (64, 64), (1, 2, 3)).save(tmp_path / name)
    assert train_stats(tmp_path, table) == stats
    (tmp_path / "3.png").unlink()  # a test image
    result = nm.fit_method("N4", stats, table, root=tmp_path)
    assert (result["n_train"], result["n_val"], result["n_features"]) == (12, 6, 3072)
    assert list(result["metrics"]) == ["val"] and result["converged"]
    (tmp_path / "3.png").write_bytes(before["3.png"])
    scored = nm.score_method(result["model"], "N4", stats, table, root=tmp_path)
    assert scored["n"] == 6 and scored["outside"] is None
    assert (tmp_path / "0.png").read_bytes() == before["0.png"]


def test_raw_features_match_the_baseline(tmp_path):
    table = toy_images(tmp_path)
    X = nm.transform(nm.build_raw(table["path"], root=tmp_path), "N0")
    np.testing.assert_array_equal(X, bl.build_features(table["path"], root=tmp_path))


def test_selection_uses_validation_and_simpler_method_on_ties():
    def result(val, test):
        return {"metrics": {"val": {"macro_f1": val}, "test": {"macro_f1": test}}}

    results = {"N0": result(0.700, 0.1), "N2": result(0.702, 0.2), "N3": result(0.704, 0.9),
               "N4": result(0.60, 0.99)}
    assert nm.select_method(results) == "N0"
    assert nm.select_method(results, tolerance=0.0) == "N3"
    results["N4"] = result(0.80, 0.0)
    assert nm.select_method(results) == "N4"


def test_frozen_split_checksum(tmp_path):
    assert sp.FROZEN_SHA256.startswith("e13890887b36")
    (tmp_path / "split_manifest.csv").write_text("image_id\n1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(tmp_path)
