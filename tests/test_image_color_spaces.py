"""Unit tests for src/image/color_spaces.py on tiny synthetic images (not real results)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.image import baseline as bl
from src.image import color_spaces as cs
from src.image import split as sp

PRIMARIES = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255], [0, 0, 0]],
                     dtype=np.uint8)


def write_noise(folder, count, size=64, seed=0):
    rng = np.random.default_rng(seed)
    names = []
    for k in range(count):
        names.append(f"{k}.png")
        Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8)).save(folder / names[-1])
    return names


def toy_table(names, splits=("train",)):
    return pd.DataFrame({"path": names,
                         "class_label": [bl.LABELS[k // len(splits) % 3] for k in range(len(names))],
                         "split": [splits[k % len(splits)] for k in range(len(names))]})


def test_rgb_identity_and_scaling():
    out = cs.scale(cs.convert(PRIMARIES, "RGB"), "RGB")
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, PRIMARIES.astype(np.float32) / 255)


def test_grayscale_luminance():
    out = cs.convert(PRIMARIES, "GRAY")
    assert out.shape == (5, 1)
    np.testing.assert_allclose(out[:, 0], [0.2125, 0.7154, 0.0721, 1.0, 0.0], atol=1e-6)


def test_hsv_primary_colors():
    out = cs.convert(PRIMARIES, "HSV")  # columns H, S, V; H as a fraction of the circle
    np.testing.assert_allclose(out[:3], [[0, 1, 1], [1 / 3, 1, 1], [2 / 3, 1, 1]], atol=1e-6)
    np.testing.assert_allclose(out[3:], [[0, 0, 1], [0, 0, 0]], atol=1e-6)
    np.testing.assert_array_equal(cs.scale(out, "HSV"), out)


def test_lab_reference_colors_and_scaling():
    out = cs.convert(PRIMARIES, "LAB")  # sRGB, D65
    expected = [[53.24, 80.09, 67.20], [87.74, -86.18, 83.18], [32.30, 79.19, -107.86],
                [100, 0, 0], [0, 0, 0]]
    np.testing.assert_allclose(out, expected, atol=0.02)
    scaled = cs.scale(out, "LAB")
    np.testing.assert_allclose(scaled[3], [1, 128 / 255, 128 / 255], atol=1e-4)
    np.testing.assert_allclose(scaled[0], [0.5324, (80.09 + 128) / 255, (67.20 + 128) / 255], atol=1e-4)
    # values outside the convention are kept, not clipped
    np.testing.assert_allclose(cs.scale(np.array([[0, 200, -200]], np.float32), "LAB"),
                               [[0, 328 / 255, -72 / 255]], rtol=1e-6)


def test_unknown_space():
    with pytest.raises(ValueError):
        cs.convert(PRIMARIES, "XYZ")


@pytest.mark.parametrize("space,features", [("RGB", 3072), ("GRAY", 1024),
                                            ("HSV", 3072), ("LAB", 3072)])
def test_features_shape_order_and_finite(space, features, tmp_path):
    names = write_noise(tmp_path, 5)
    before = {n: (tmp_path / n).read_bytes() for n in names}
    X, ranges = cs.build_features(names, space, root=tmp_path, chunk=2)
    assert X.shape == (5, features) and X.dtype == np.float32 and cs.n_features(space) == features
    assert np.isfinite(X).all() and ranges["outside_0_1"] == 0
    assert X.min() >= -1e-6 and X.max() <= 1 + 1e-6
    assert len(ranges["min"]) == len(cs.CHANNELS[space])
    # same rows whatever the chunk size, and reversed paths give reversed rows
    reversed_X, _ = cs.build_features(names[::-1], space, root=tmp_path, chunk=5)
    np.testing.assert_array_equal(X, reversed_X[::-1])
    # operation order: BOX to 32 first, then conversion
    with Image.open(tmp_path / names[1]) as image:
        small = bl.rgb_vector(image, 32).reshape(32, 32, 3)
    np.testing.assert_allclose(X[1], cs.scale(cs.convert(small, space), space).reshape(-1),
                               rtol=1e-6)
    assert {n: (tmp_path / n).read_bytes() for n in names} == before


def test_rgb_features_equal_the_baseline(tmp_path):
    names = write_noise(tmp_path, 4)
    X, _ = cs.build_features(names, "RGB", root=tmp_path)
    np.testing.assert_array_equal(X, bl.build_features(names, root=tmp_path))


def test_channel_order_is_interleaved(tmp_path):
    Image.new("RGB", (64, 64), (255, 0, 0)).save(tmp_path / "red.png")
    X, ranges = cs.build_features(["red.png"], "RGB", root=tmp_path)
    np.testing.assert_array_equal(X[0, :6], [1, 0, 0, 1, 0, 0])
    X, ranges = cs.build_features(["red.png"], "LAB", root=tmp_path)
    np.testing.assert_allclose(X[0, :3], [0.5324, 0.8160, 0.7655], atol=1e-3)
    X, ranges = cs.build_features(["red.png"], "HSV", root=tmp_path)
    np.testing.assert_array_equal(X[0, :3], [0, 1, 1])
    assert ranges["near_wrap_share"] == 1 and ranges["low_saturation_share"] == 0


def test_pca_components_and_variance():
    X = np.random.default_rng(0).random((80, 200), dtype=np.float32)
    before = X.copy()
    pca = cs.fit_pca(X)
    assert pca.n_components_ == 50 and pca.svd_solver == "randomized" and pca.random_state == 42
    cumulative = cs.variance_summary(pca.explained_variance_ratio_)
    assert len(cumulative) == 50 and (np.diff(cumulative) >= 0).all()
    assert 0 < cumulative[0] < cumulative[-1] <= 1
    np.testing.assert_array_equal(X, before)
    np.testing.assert_array_equal(cs.fit_pca(X).components_, pca.components_)
    with pytest.raises(ValueError):
        cs.variance_summary([0.7, 0.6])
    with pytest.raises(ValueError):
        cs.variance_summary([0.5, -0.1])


def test_pca_uses_train_rows_only(tmp_path):
    names = write_noise(tmp_path, 90, size=32)
    table = toy_table(names, ("train", "train", "val"))
    first = cs.space_pca("GRAY", table, root=tmp_path)
    assert (first["n_train"], first["n_features"], first["n_components"]) == (60, 1024, 50)
    assert first["channel_variance"].tolist() == [1.0]
    for name in table.loc[table["split"] != "train", "path"]:
        Image.new("RGB", (32, 32), (255, 0, 0)).save(tmp_path / name)  # change val rows
    second = cs.space_pca("GRAY", table, root=tmp_path, check_exact=False)
    np.testing.assert_array_equal(first["ratios"], second["ratios"])
    assert first["total_variance"] == second["total_variance"]
    np.testing.assert_allclose(first["cumulative"], first["exact_cumulative"], atol=0.02)


def test_fit_and_score_use_the_right_rows(tmp_path):
    colors = [(250, 10, 10), (10, 250, 10), (10, 10, 250)]
    names = []
    for k in range(24):
        names.append(f"{k}.png")
        Image.new("RGB", (64, 64), colors[k // 4 % 3]).save(tmp_path / names[-1])
    table = toy_table(names, ("train", "train", "val", "test"))
    (tmp_path / "3.png").unlink()  # a test image: fitting must not read it
    result = cs.fit_space("HSV", table, root=tmp_path)
    assert (result["n_train"], result["n_val"], result["n_features"]) == (12, 6, 3072)
    assert list(result["metrics"]) == ["val"] and result["converged"]
    Image.new("RGB", (64, 64), colors[0]).save(tmp_path / "3.png")
    scored = cs.score_space(result["model"], "HSV", table, root=tmp_path)
    assert scored["n"] == 6 and len(scored["predictions"]) == 6


def test_selection_rule():
    def result(macro_f1, features):
        return {"metrics": {"val": {"macro_f1": macro_f1}}, "n_features": features}

    results = {"RGB": result(0.700, 3072), "GRAY": result(0.60, 1024),
               "HSV": result(0.703, 3072), "LAB": result(0.704, 3072)}
    assert cs.select_space(results) == "RGB"                    # tie, same size: simplest
    assert cs.select_space(results, tolerance=0.0) == "LAB"
    results["GRAY"] = result(0.700, 1024)
    assert cs.select_space(results) == "GRAY"                   # tie: fewer features
    results["LAB"] = result(0.80, 3072)
    assert cs.select_space(results) == "LAB"


def test_color_experiments_use_the_frozen_split_checksum(tmp_path):
    assert sp.FROZEN_SHA256.startswith("e13890887b36")
    (tmp_path / "split_manifest.csv").write_text("image_id\n1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(tmp_path)
