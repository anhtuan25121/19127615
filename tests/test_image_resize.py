"""Unit tests for src/image/resize.py on tiny synthetic images (not real results)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio

from src.image import baseline as bl
from src.image import resize as rz
from src.image import split as sp


def noise_image(size=256, seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (size, size, 3), dtype=np.uint8))


@pytest.mark.parametrize("size", rz.RESOLUTIONS)
def test_dimensions_rgb_and_features(size, tmp_path):
    image = noise_image()
    small = rz.downsample(image, size)
    assert small.size == (size, size) and small.mode == "RGB"
    rebuilt = rz.reconstruct(image, size)
    assert rebuilt.shape == (256, 256, 3) and rebuilt.dtype == np.uint8
    image.save(tmp_path / "a.png")
    X = bl.build_features(["a.png"], size=size, root=tmp_path)
    assert X.shape == (1, size * size * 3) and X.dtype == np.float32
    assert 0 <= X.min() and X.max() <= 1
    np.testing.assert_allclose(X[0], np.asarray(small).reshape(-1) / 255, rtol=1e-6)


def test_resampling_is_box_down_bicubic_up():
    assert rz.DOWNSAMPLE == Image.Resampling.BOX == bl.BASELINE_RESAMPLE
    assert rz.UPSAMPLE == Image.Resampling.BICUBIC
    array = np.zeros((4, 4, 3), dtype=np.uint8)
    array[0, 0] = 200  # BOX averages the four pixels of the block
    assert np.asarray(rz.downsample(Image.fromarray(array), 2))[0, 0, 0] == 50


def test_identity_reconstruction_and_infinite_psnr():
    flat = Image.new("RGB", (256, 256), (10, 200, 30))
    original, rebuilt = np.asarray(flat), rz.reconstruct(flat, 32)
    assert np.array_equal(original, rebuilt)
    assert rz.ssim_rgb(original, rebuilt) == pytest.approx(1.0)
    assert rz.mse_rgb(original, rebuilt) == 0 and rz.psnr_rgb(original, rebuilt) == float("inf")


def test_psnr_by_hand_without_uint8_overflow():
    zero = np.zeros((8, 8, 3), dtype=np.uint8)
    full = np.full((8, 8, 3), 255, dtype=np.uint8)
    assert rz.mse_rgb(zero, full) == 255 ** 2 and rz.psnr_rgb(zero, full) == pytest.approx(0)
    ten = np.full((8, 8, 3), 10, dtype=np.uint8)
    assert rz.mse_rgb(zero, ten) == 100  # uint8 arithmetic would give a different value
    assert rz.psnr_rgb(zero, ten) == pytest.approx(10 * np.log10(255 ** 2 / 100))
    a, b = np.asarray(noise_image(seed=1)), np.asarray(noise_image(seed=2))
    assert rz.psnr_rgb(a, b) == pytest.approx(peak_signal_noise_ratio(a, b, data_range=255))
    with pytest.raises(ValueError):
        rz.mse_rgb(zero, zero[:4])


def test_ssim_constant_images_by_formula():
    a = np.full((16, 16, 3), 100, dtype=np.uint8)
    b = np.full((16, 16, 3), 120, dtype=np.uint8)
    c1 = (0.01 * 255) ** 2  # variances are zero, only the luminance term remains
    expected = (2 * 100 * 120 + c1) / (100 ** 2 + 120 ** 2 + c1)
    assert rz.ssim_rgb(a, b) == pytest.approx(expected)
    assert rz.ssim_rgb(a, a) == pytest.approx(1.0)


def test_quality_keeps_order_and_original_files(tmp_path):
    names = []
    for k in range(3):
        names.append(f"{k}.png")
        noise_image(seed=k).save(tmp_path / names[-1])
    Image.new("RGB", (256, 256), (5, 5, 5)).save(tmp_path / "flat.png")
    names.append("flat.png")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    low = rz.evaluate_quality(names, 32, root=tmp_path, workers=1)
    high = rz.evaluate_quality(names, 128, root=tmp_path, workers=1)
    parallel = rz.evaluate_quality(names, 32, root=tmp_path, workers=2)
    pd.testing.assert_frame_equal(low, parallel)
    assert len(low) == 4 and np.isinf(low["psnr"].iloc[3])
    assert (high["ssim"].iloc[:3] > low["ssim"].iloc[:3]).all()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    summary = rz.quality_summary(low["psnr"])
    assert summary["images"] == 4 and summary["infinite"] == 1
    assert summary["mean"] == pytest.approx(low["psnr"].iloc[:3].mean())


def test_split_order_keeps_image_order_inside_each_split():
    table = pd.DataFrame({"path": list("abcdef"),
                          "split": ["test", "train", "val", "train", "test", "val"]})
    ordered = rz.split_order(table)
    assert ordered["split"].tolist() == ["train", "train", "val", "val", "test", "test"]
    assert ordered["path"].tolist() == ["b", "d", "c", "f", "a", "e"]


def test_take_rows_view_and_copy():
    array = np.arange(10.0).reshape(5, 2)
    view = bl.take_rows(array, np.array([False, True, True, False, False]))
    assert np.shares_memory(view, array) and not view.flags.writeable and array.flags.writeable
    copy = bl.take_rows(array, np.array([True, False, True, False, False]))
    assert not np.shares_memory(copy, array)
    assert np.array_equal(copy, array[[0, 2]]) and np.array_equal(view, array[1:3])


def test_contiguous_rows_give_the_same_model_as_scattered_rows():
    """Backward compatibility: reordering by split does not change the fitted model."""
    rng = np.random.default_rng(0)
    labels = np.array(bl.LABELS[:3] * 40)
    X = (rng.normal(0, 0.3, (120, 3)) + np.eye(3)[np.arange(120) % 3]).astype(np.float32)
    split = np.array((["train", "train", "val", "test"] * 30))
    mixed = bl.evaluate(X, labels, split)
    order = rz.split_order(pd.DataFrame({"row": np.arange(120), "split": split}))["row"].to_numpy()
    ordered = bl.evaluate(X[order], labels[order], split[order])
    np.testing.assert_array_equal(mixed["model"].coef_, ordered["model"].coef_)
    assert mixed["metrics"] == ordered["metrics"]


def test_fit_and_score_use_the_right_rows(tmp_path):
    colors = [(250, 10, 10), (10, 250, 10), (10, 10, 250)]
    rows = []
    for k in range(24):
        split = ("train", "train", "val", "test")[k % 4]
        label = k // 4 % 3
        Image.new("RGB", (64, 64), colors[label]).save(tmp_path / f"{k}.png")
        rows.append({"path": f"{k}.png", "class_label": bl.LABELS[label], "split": split})
    table = pd.DataFrame(rows)
    (tmp_path / "3.png").unlink()  # a test image: fitting must not read it
    result = rz.fit_resolution(32, table, root=tmp_path)
    assert (result["n_train"], result["n_val"], result["n_features"]) == (12, 6, 3072)
    assert list(result["metrics"]) == ["val"] and result["metrics"]["val"]["accuracy"] == 1
    assert result["converged"] and result["warnings"] == [] and result["peak_memory_mb"] > 0
    noise_image(64).save(tmp_path / "3.png")
    scored = rz.score_split(result["model"], 32, table, "test", root=tmp_path)
    assert scored["n"] == 6 and len(scored["predictions"]) == 6


def test_resize_uses_the_frozen_split_checksum(tmp_path):
    assert sp.FROZEN_SHA256.startswith("e13890887b36")
    (tmp_path / "split_manifest.csv").write_text("image_id\n1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(tmp_path)


def test_optimality_check():
    rng = np.random.default_rng(0)
    labels = np.array(bl.LABELS[:3] * 40)
    X = (rng.normal(0, 0.3, (120, 3)) + np.eye(3)[np.arange(120) % 3]).astype(np.float32)
    model = bl.make_classifier().fit(X, labels)
    solved = rz.optimality(model, X, labels, chunk=7)
    assert solved["max_gradient"] < 2 * model.tol
    model.coef_ = np.zeros_like(model.coef_)
    model.intercept_ = np.zeros_like(model.intercept_)
    start = rz.optimality(model, X, labels)  # all probabilities are 1/3
    assert start["train_log_loss"] == pytest.approx(np.log(3)) and start["weight_norm"] == 0
    assert start["max_gradient"] > 0.1


def test_selection_tolerance_prefers_fewer_features():
    def result(macro_f1, n_features):
        return {"metrics": {"val": {"macro_f1": macro_f1}}, "n_features": n_features}

    results = {"small": result(0.700, 10), "large": result(0.704, 20), "other": result(0.60, 5)}
    assert bl.select_by_validation(results) == "large"
    assert bl.select_by_validation(results, tolerance=0.005) == "small"
    assert bl.select_by_validation(results, tolerance=0.003) == "large"
