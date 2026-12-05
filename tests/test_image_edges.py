"""Tests of src.image.edges on small synthetic data (no dataset, no large fits)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from skimage.filters import prewitt, sobel

from src.image import baseline as bl
from src.image import edges as ed
from src.image import split as sp

THRESHOLDS = {"S1": 0.05, "S2": 0.2, "P1": 0.05, "P2": 0.2}


def step(vertical=True, side=256):
    gray = np.zeros((side, side))
    if vertical:
        gray[:, side // 2:] = 1.0
    else:
        gray[side // 2:, :] = 1.0
    return gray


def toy_table(folder, n=48):
    """Random 256 x 256 images; texture strength depends on the class."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        label = i % 3
        pixels = 100 + rng.integers(0, 20 + 60 * label, (256, 256, 3))
        Image.fromarray(pixels.astype(np.uint8)).save(folder / f"{i}.png")
        rows.append({"image_id": f"i{i:03d}", "path": f"{i}.png", "class_label": bl.LABELS[label],
                     "group_id": f"g{i // 2}", "split": ("train", "train", "val", "test")[i % 4]})
    return pd.DataFrame(rows)


def test_grayscale_formula_and_range():
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 255]]], dtype=np.uint8)
    np.testing.assert_allclose(ed.grayscale(rgb)[0], [0.2125, 0.7154, 0.0721, 1.0])


def test_constant_image_has_no_edges():
    maps = ed.edge_maps(np.full((256, 256), 0.5), THRESHOLDS)
    assert list(maps) == list(ed.DETECTORS)
    for edge_map in maps.values():
        assert edge_map.dtype == bool and edge_map.shape == (256, 256) and not edge_map.any()


@pytest.mark.parametrize("function", [sobel, prewitt])
def test_gradient_of_unit_step_in_both_directions(function):
    # normalised kernels: Gx = 1 next to the step, magnitude sqrt(1 / 2)
    expected = np.sqrt(0.5)
    for vertical in (True, False):
        magnitude = function(step(vertical, 8))
        line = magnitude[4, :] if vertical else magnitude[:, 4]
        np.testing.assert_allclose(line, [0, 0, 0, expected, expected, 0, 0, 0], atol=1e-12)


def test_sobel_and_prewitt_weights_differ_on_a_corner():
    corner = np.zeros((3, 3))
    corner[0, 0] = 1.0  # a diagonal neighbour of the centre: weight 1/4 against 1/3
    assert sobel(corner)[1, 1] == pytest.approx(0.25)
    assert prewitt(corner)[1, 1] == pytest.approx(1 / 3)


def test_all_six_configurations_find_the_step_and_stricter_is_sparser():
    rng = np.random.default_rng(0)
    noisy = np.clip(step() * 0.6 + 0.2 + rng.normal(0, 0.05, (256, 256)), 0, 1)
    maps = ed.edge_maps(noisy, THRESHOLDS)
    for name in ed.DETECTORS:
        assert maps[name][10:-10, 126:130].any(), name
    assert maps["S2"].sum() < maps["S1"].sum() and maps["P2"].sum() < maps["P1"].sum()
    assert ed.CANNY_CONFIGS["C1"] != ed.CANNY_CONFIGS["C2"]
    assert maps["C2"].sum() < maps["C1"].sum()


def test_block_counts_density_and_flattening_order():
    edge_map = np.zeros((256, 256), dtype=bool)
    edge_map[0:8, 8:16] = True   # block row 0, column 1
    edge_map[8:12, 0:8] = True   # half of block row 1, column 0
    counts = ed.block_counts(edge_map)
    assert counts.shape == (1024,) and counts.dtype == np.uint8
    assert counts[1] == 64 and counts[32] == 32 and counts.sum() == edge_map.sum()
    stacked = np.stack([counts] * 6)[None]
    occupancy = ed.occupancy(counts)
    assert occupancy.dtype == np.float32 and occupancy.min() >= 0 and occupancy.max() == 1
    assert ed.densities(stacked)[0, 0] == edge_map.mean() == occupancy.astype(np.float64).mean()
    full = np.ones((1, 6, 1024), dtype=np.uint8) * 64
    assert (ed.densities(full) == 1).all() and (ed.densities(full * 0) == 0).all()
    with pytest.raises(ValueError):
        ed.block_counts(np.zeros((250, 256), dtype=bool))


def test_block_mean_equals_pil_box_on_floats():
    edge_map = np.random.default_rng(2).random((256, 256)) < 0.2
    box = Image.fromarray(edge_map.astype(np.float32), mode="F").resize((32, 32), Image.Resampling.BOX)
    np.testing.assert_allclose(ed.occupancy(ed.block_counts(edge_map)), np.asarray(box).ravel(), atol=1e-6)


def test_thresholds_use_train_images_only(tmp_path):
    table = toy_table(tmp_path, n=12)
    first = ed.fit_thresholds(table, root=tmp_path, workers=1, per_image=100)
    for row in table[table["split"] != "train"].itertuples():
        Image.fromarray(np.zeros((256, 256, 3), np.uint8)).save(tmp_path / row.path)
    again = ed.fit_thresholds(table.sample(frac=1, random_state=3), root=tmp_path, workers=1, per_image=100)
    assert first == pytest.approx(again)
    assert 0 < first["S1"] < first["S2"] and 0 < first["P1"] < first["P2"]


def test_extraction_is_ordered_deterministic_and_keeps_images(tmp_path):
    table = toy_table(tmp_path, n=6)
    before = {p: p.read_bytes() for p in tmp_path.glob("*.png")}
    counts = ed.extract(table["path"], THRESHOLDS, root=tmp_path, workers=1)
    reversed_counts = ed.extract(table["path"][::-1], THRESHOLDS, root=tmp_path, workers=1)
    assert counts.shape == (6, 6, 1024) and counts.max() <= 64
    np.testing.assert_array_equal(counts, reversed_counts[::-1])
    assert np.isfinite(ed.occupancy(counts)).all()
    assert {p: p.read_bytes() for p in tmp_path.glob("*.png")} == before


def test_anova_and_effect_sizes_on_a_known_example():
    values = [1, 2, 3, 2, 3, 4, 5, 6, 7]
    labels = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    result = ed.anova(values, labels)
    # grand mean 11/3; SSB = 26, SSW = 6, F = (26/2) / (6/6) = 13
    assert result["ss_between"] == pytest.approx(26) and result["ss_within"] == pytest.approx(6)
    assert (result["df_between"], result["df_within"]) == (2, 6)
    assert result["F"] == pytest.approx(13)
    assert result["F"] == pytest.approx(result["ms_between"] / result["ms_within"])
    assert result["eta_squared"] == pytest.approx(26 / 32)
    assert result["omega_squared"] == pytest.approx((26 - 2) / (32 + 1))


def test_omega_squared_may_be_negative_and_degenerate_input_is_rejected():
    result = ed.anova([1, 5, 2, 4], ["a", "a", "b", "b"])
    assert result["eta_squared"] == 0 and result["omega_squared"] < 0
    with pytest.raises(ValueError):
        ed.anova([1, 1, 2, 2], ["a", "a", "b", "b"])
    with pytest.raises(ValueError):
        ed.anova([1, 2, 3], ["a", "a", "b"])
    with pytest.raises(ValueError):
        ed.anova([1, np.nan, 2, 3], ["a", "a", "b", "b"])


def test_welch_two_groups_equals_welch_t_squared_and_kruskal_runs():
    values = [1.0, 2, 3, 4, 10, 14, 18, 30, 31]
    labels = ["a"] * 4 + ["b"] * 5
    from scipy import stats
    t = stats.ttest_ind(values[:4], values[4:], equal_var=False)
    result = ed.welch(values, labels)
    assert result["F"] == pytest.approx(t.statistic ** 2) and result["p"] == pytest.approx(t.pvalue)
    assert ed.kruskal(values, labels)["H"] > 0
    assert ed.brown_forsythe(values, labels)["variance_ratio"] > 1
    np.testing.assert_allclose(ed.residuals([1, 3, 10, 20], ["a", "a", "b", "b"]), [-1, 1, -5, 5])


def test_holm_and_pairwise():
    np.testing.assert_allclose(ed.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
    pairs = ed.pairwise_welch([1, 2, 3, 2, 3, 4, 9, 10, 11], ["a"] * 3 + ["b"] * 3 + ["c"] * 3)
    assert len(pairs) == 3 and pairs.loc[0, "cohen_d"] == pytest.approx(-1)
    assert (pairs["p_holm"] >= pairs["p"]).all()


def test_icc_is_high_for_identical_group_members():
    rng = np.random.default_rng(0)
    base = rng.normal(size=50)
    groups = np.repeat(np.arange(50), 3)
    assert ed.icc(np.repeat(base, 3) + rng.normal(0, 0.01, 150), groups) > 0.99
    assert abs(ed.icc(rng.normal(size=150), groups)) < 0.25


def test_representatives_one_per_group_and_label():
    table = pd.DataFrame({"image_id": list("abcdef"), "group_id": [1, 1, 1, 2, 3, 3],
                          "class_label": ["x", "x", "y", "x", "y", "y"]}, index=range(10, 16))
    mask = ed.representatives(table)
    chosen = table[mask]
    assert len(chosen) == 4 and not chosen.duplicated(["group_id", "class_label"]).any()
    shuffled = table.sample(frac=1, random_state=1)
    assert set(shuffled[ed.representatives(shuffled)]["image_id"]) == set(chosen["image_id"])


def test_dark_background_criterion():
    X = np.full((3, 32 * 32 * 3), 0.5, dtype=np.float32)
    X[1] = 0.0
    image = X[2].reshape(32, 32, 3)
    image[0, 0] = 0.0  # one dark corner is not enough
    assert ed.dark_background(X).tolist() == [False, True, False]


def test_features_concatenation_and_fit_never_takes_test_rows(tmp_path):
    table = toy_table(tmp_path)
    counts = ed.extract(table["path"], THRESHOLDS, root=tmp_path, workers=1)[:, 0]
    rgb = ed.features_for(table, use_rgb=True, root=tmp_path)
    both = ed.features_for(table, counts, use_rgb=True, root=tmp_path)
    assert both.shape == (len(table), 4096) and both.dtype == np.float32
    np.testing.assert_array_equal(both[:, :3072], rgb)
    np.testing.assert_array_equal(rgb, bl.build_features(table["path"], root=tmp_path))
    np.testing.assert_array_equal(both[:, 3072:], ed.occupancy(counts))
    with pytest.raises(ValueError):
        ed.features_for(table, counts[:-1], root=tmp_path)
    with pytest.raises(ValueError):
        ed.fit_config("E1", table, counts, root=tmp_path)
    keep = (table["split"] != "test").to_numpy()
    order = np.argsort(table[keep]["split"].map({"train": 0, "val": 1}), kind="stable")
    used = table[keep].iloc[order]
    result = ed.fit_config("E1", used, counts[keep][order], root=tmp_path)
    assert result["n_features"] == 1024 and list(result["metrics"]) == ["val"]
    scored = ed.score_config(result["model"], table[~keep], counts[~keep], root=tmp_path)
    assert scored["n"] == int((~keep).sum())


def test_selection_uses_validation_and_the_fixed_tie_order():
    def result(f1, features, test_f1):
        return {"metrics": {"val": {"macro_f1": f1}, "test": {"macro_f1": test_f1}},
                "n_features": features}

    results = {"E1": result(0.500, 1024, 0.1), "E3": result(0.497, 1024, 0.1),
               "E5": result(0.501, 1024, 0.9), "E2": result(0.400, 1024, 0.99)}
    assert ed.select_edge(results) == "E3"   # Prewitt first among the tied
    results["E5"] = result(0.520, 1024, 0.0)
    assert ed.select_edge(results) == "E5"
    results["E0"] = result(0.666, 3072, 0.0)
    results["E7"] = result(0.669, 4096, 0.9)
    assert ed.select_final(results) == "E0"
    results["E7"] = result(0.680, 4096, 0.0)
    assert ed.select_final(results) == "E7"


def test_frozen_split_checksum_is_enforced(tmp_path):
    (tmp_path / "split_manifest.csv").write_text("image_id\nx\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(out_dir=tmp_path)
