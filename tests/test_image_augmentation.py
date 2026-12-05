"""Unit tests for src/image/augmentation.py on tiny synthetic data (not real results)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.linear_model import LogisticRegression

from src.image import augmentation as ag
from src.image import baseline as bl
from src.image import color_spaces as cs
from src.image import split as sp


def noise_image(size=64, seed=0, low=0, high=256):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(low, high, (size, size, 3), dtype=np.uint8))


def toy_table(folder=None, n=48, splits=("train", "train", "val", "test"), size=64):
    rows = []
    for k in range(n):
        label = bl.LABELS[k // len(splits) % 3]
        split = splits[k % len(splits)]
        if folder is not None:
            noise_image(size, seed=k).save(folder / f"{k}.png")
        rows.append({"image_id": f"id{k:03d}", "path": f"{k}.png", "class_label": label,
                     "group_id": f"g{k}", "split": split})
    return pd.DataFrame(rows)


def test_flips():
    image = noise_image()
    array = np.asarray(image)
    np.testing.assert_array_equal(np.asarray(ag.flip_horizontal(image)), array[:, ::-1])
    np.testing.assert_array_equal(np.asarray(ag.flip_vertical(image)), array[::-1])


def test_rotation_keeps_shape_and_has_no_black_corners():
    bright = Image.new("RGB", (64, 64), (200, 120, 40))
    turned = ag.rotate(bright, 15)
    assert turned.size == (64, 64) and turned.mode == "RGB"
    np.testing.assert_array_equal(np.asarray(turned), np.asarray(bright))  # reflected, not filled
    image = noise_image()
    assert not np.array_equal(np.asarray(ag.rotate(image, 10)), np.asarray(image))
    np.testing.assert_array_equal(np.asarray(ag.rotate(image, 0)), np.asarray(image))


def test_crop():
    array = np.zeros((64, 64, 3), dtype=np.uint8)
    array[:, :32] = 255
    out = ag.crop_resize(Image.fromarray(array), side=32, left=0, top=10)  # only the white half
    assert out.size == (64, 64) and (np.asarray(out) == 255).all()


def test_noise_is_reproducible_clipped_and_does_not_wrap():
    image = Image.new("RGB", (64, 64), (254, 1, 128))
    a, b = ag.gaussian_noise(image, 8, seed=5), ag.gaussian_noise(image, 8, seed=5)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(ag.gaussian_noise(image, 8, seed=6)))
    values = np.asarray(a).astype(int)
    assert values[..., 0].min() > 200 and values[..., 1].max() < 60  # no uint8 overflow
    assert values.max() <= 255 and values.min() >= 0
    assert values[..., 2].std() == pytest.approx(8, rel=0.1)


def test_brightness_and_contrast():
    image = noise_image(low=60, high=180)
    base = np.asarray(image, dtype=float)
    brighter = np.asarray(ag.brightness_contrast(image, 1.15, 1.0), dtype=float)
    assert brighter.mean() == pytest.approx(1.15 * base.mean(), rel=0.01)
    flatter = np.asarray(ag.brightness_contrast(image, 1.0, 0.85), dtype=float)
    assert flatter.std() < base.std()


@pytest.mark.parametrize("family", ag.FAMILIES)
def test_augment_is_valid_deterministic_and_keeps_input(family):
    image = noise_image()
    before = np.asarray(image).copy()
    out, params = ag.augment(image, family, seed=123)
    again, params_again = ag.augment(image, family, seed=123)
    assert out.mode == "RGB" and out.size == image.size and params == params_again
    np.testing.assert_array_equal(np.asarray(out), np.asarray(again))
    np.testing.assert_array_equal(np.asarray(image), before)


def test_parameter_ranges():
    for seed in range(200):
        angle = ag.sample_params("rotate", seed)["angle"]
        assert 5 <= abs(angle) <= 15
        crop = ag.sample_params("crop", seed)
        assert 218 <= crop["crop_side"] <= 243
        assert 0 <= crop["crop_left"] <= 256 - crop["crop_side"]
        assert 3 <= ag.sample_params("noise", seed)["sigma"] <= 8
        for value in ag.sample_params("brightness_contrast", seed).values():
            assert 0.05 - 1e-9 <= abs(value - 1) <= 0.15 + 1e-9
    with pytest.raises(ValueError):
        ag.sample_params("shear", 0)


def test_stable_seed_is_fixed_across_runs():
    # a literal value: Python's salted hash() would change between processes
    assert ag.stable_hash("id001", "params") == ag.stable_hash("id001", "params", seed=42)
    assert ag.stable_hash("id001", "params") != ag.stable_hash("id001", "assign")
    assert ag.stable_hash("id001", "params") != ag.stable_hash("id001", "params", seed=43)
    import hashlib
    digest = hashlib.sha256(b"42|params|id001").digest()
    assert ag.stable_hash("id001", "params") == int.from_bytes(digest[:8], "big")


def test_plan_covers_train_once_with_provenance_and_balance():
    table = toy_table()
    plan = ag.build_plan(table, size=(64, 64))
    train = table[table["split"] == "train"]
    assert len(plan) == len(train) == 24
    assert sorted(plan["source_image_id"]) == sorted(train["image_id"])
    assert not set(plan["source_image_id"]) & set(table.loc[table["split"] != "train", "image_id"])
    assert plan["augmented_id"].is_unique and not set(plan["augmented_id"]) & set(table["image_id"])
    merged = plan.merge(train, left_on="source_image_id", right_on="image_id", suffixes=("", "_src"))
    assert (merged["class_label"] == merged["class_label_src"]).all()
    assert (merged["group_id"] == merged["group_id_src"]).all()
    counts = plan["family"].value_counts()
    assert counts.max() - counts.min() <= 1 and len(counts) == 6
    per_class = pd.crosstab(plan["class_label"], plan["family"])
    assert (per_class.max(axis=1) - per_class.min(axis=1)).max() <= 1
    shuffled = ag.build_plan(table.sample(frac=1, random_state=1), size=(64, 64))
    pd.testing.assert_frame_equal(plan, shuffled)


def test_check_plan_rejects_leaks():
    table = toy_table()
    plan = ag.build_plan(table, size=(64, 64))
    leaked = plan.copy()
    leaked.loc[0, "source_image_id"] = table.loc[table["split"] == "val", "image_id"].iloc[0]
    with pytest.raises(ValueError):
        ag.check_plan(leaked, table)
    relabeled = plan.copy()
    relabeled.loc[0, "class_label"] = bl.LABELS[9]
    with pytest.raises(ValueError):
        ag.check_plan(relabeled, table)
    collided = plan.copy()
    collided.loc[0, "augmented_id"] = table["image_id"].iloc[1]
    with pytest.raises(ValueError):
        ag.check_plan(collided, table)


def test_pairs_features_order_independent_and_originals_untouched(tmp_path):
    table = toy_table(tmp_path)
    plan = ag.build_plan(table, size=(64, 64))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    pairs = ag.build_pairs(plan, root=tmp_path)
    assert pairs["original"].shape == pairs["augmented"].shape == (24, 3072)
    np.testing.assert_array_equal(pairs["original"].astype(np.float32) / 255,
                                  bl.build_features(plan["path"], root=tmp_path))
    backwards = ag.build_pairs(plan.iloc[::-1], root=tmp_path)
    np.testing.assert_array_equal(pairs["augmented"], backwards["augmented"][::-1])
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
    metrics = ag.pair_metrics(pairs["original"], pairs["augmented"], pairs["rmse_256"])
    assert len(metrics) == 24 and np.isfinite(metrics.to_numpy()).all()
    same = ag.pair_metrics(pairs["original"], pairs["original"])
    assert (same["l2"] == 0).all() and (same["d_mean_R"] == 0).all()


def test_stratified_sample_is_fixed_and_proportional():
    labels = np.array(["a"] * 600 + ["b"] * 300 + ["c"] * 101)
    chosen = ag.stratified_sample(labels, n=100)
    np.testing.assert_array_equal(chosen, ag.stratified_sample(labels, n=100))
    assert len(chosen) == len(set(chosen.tolist())) == 100
    names, counts = np.unique(labels[chosen], return_counts=True)
    assert names.tolist() == ["a", "b", "c"] and counts.tolist() == [60, 30, 10]


def test_neighbour_measures_exclude_self_and_pair():
    reference = np.array([[0.0], [1], [2], [100], [101]])
    labels = np.array(["a", "a", "a", "b", "b"])
    purity = ag.neighbour_purity(reference[:1], reference, labels[:1], labels, exclude=[0], k=2)
    assert purity.tolist() == [1.0]
    purity = ag.neighbour_purity(np.array([[100.4]]), reference, np.array(["b"]), labels,
                                 exclude=[3], k=1)
    assert purity.tolist() == [1.0]
    # originals at 0, 1, 100 (no distance ties); each augmented point on its own source
    embedding = np.array([[0.0], [1], [100], [0], [1], [100]])
    share = ag.other_half_share(embedding, n_pairs=3, k=2)
    assert len(share) == 6 and (share == 0.5).all()  # the pair itself is not counted


def test_pca_is_fitted_on_train_features_only(tmp_path):
    table = toy_table(tmp_path, n=120, size=32)
    plan = ag.build_plan(table, size=(32, 32))
    first = cs.fit_pca(ag.build_pairs(plan, root=tmp_path)["original"].astype(np.float32))
    for path in table.loc[table["split"] != "train", "path"]:
        Image.new("RGB", (32, 32), (255, 0, 0)).save(tmp_path / path)
    second = cs.fit_pca(ag.build_pairs(plan, root=tmp_path)["original"].astype(np.float32))
    np.testing.assert_array_equal(first.components_, second.components_)


def test_fit_config_rows_and_no_test_reading(tmp_path):
    table = toy_table(tmp_path)
    plan = ag.build_plan(table, size=(64, 64))
    for path in table.loc[table["split"] == "test", "path"]:
        (tmp_path / path).unlink()
    results = {name: ag.fit_config(name, table, plan, root=tmp_path) for name in ag.CONFIGS}
    assert [results[n]["n_train"] for n in ag.CONFIGS] == [24, 48, 48]
    assert all(r["n_val"] == 12 and r["n_features"] == 3072 for r in results.values())
    assert results["M1"]["augmented_sha256"] == ag.array_sha256(
        ag.build_pairs(plan, root=tmp_path)["augmented"])
    assert np.isnan(results["M0"]["train_accuracy_augmented"])
    with pytest.raises(ValueError):
        ag.fit_config("M2", table, plan, root=tmp_path)


def test_duplicated_rows_act_like_double_c():
    """sklearn minimises mean loss + ||W||^2 / (2 C n): repeating rows doubles C."""
    rng = np.random.default_rng(0)
    y = np.arange(90) % 3
    x = rng.normal(0, 0.6, (90, 4)) + np.eye(4)[y]
    options = {"solver": "lbfgs", "tol": 1e-10, "max_iter": 20000}
    twice = LogisticRegression(C=1.0, **options).fit(np.vstack([x, x]), np.concatenate([y, y]))
    double_c = LogisticRegression(C=2.0, **options).fit(x, y)
    np.testing.assert_allclose(twice.coef_, double_c.coef_, atol=1e-5)
    assert np.abs(LogisticRegression(C=1.0, **options).fit(x, y).coef_ - twice.coef_).max() > 0.01


def test_selection_uses_validation_prefers_fewer_samples_and_ignores_control():
    def result(val, test, n_train):
        return {"metrics": {"val": {"macro_f1": val}, "test": {"macro_f1": test}}, "n_train": n_train}

    results = {"M0": result(0.700, 0.1, 10), "M1": result(0.704, 0.9, 20), "Mdup": result(0.9, 0.9, 20)}
    assert ag.select_config(results) == "M0"
    assert ag.select_config(results, tolerance=0.0) == "M1"
    results["M1"] = result(0.72, 0.0, 20)
    assert ag.select_config(results) == "M1"


def test_frozen_split_checksum(tmp_path):
    assert sp.FROZEN_SHA256.startswith("e13890887b36")
    (tmp_path / "split_manifest.csv").write_text("image_id\n1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(tmp_path)
