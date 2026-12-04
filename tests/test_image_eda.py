"""Unit tests for src/image/eda.py on tiny synthetic images (not real results)."""
import hashlib

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.image import eda


def smooth_image(seed, size=64):
    """A random but smooth RGB image, so that its pHash is stable."""
    small = np.random.default_rng(seed).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    return np.asarray(Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC))


@pytest.fixture
def dataset(tmp_path):
    """Five PNG files: a, an exact copy, the same pixels saved differently, two others."""
    arrays = {"i0": smooth_image(1), "i1": smooth_image(1), "i2": smooth_image(1),
              "i3": smooth_image(2), "i4": smooth_image(3)}
    classes = {"i0": "A", "i1": "A", "i2": "A", "i3": "B", "i4": "B"}
    rows = []
    for name, array in arrays.items():
        path = tmp_path / f"{name}.png"
        Image.fromarray(array).save(path, compress_level=0 if name == "i2" else 9)
        rows.append({"image_id": name, "path": path.name, "class_label": classes[name],
                     "width": 64, "height": 64, "mode": "RGB", "valid": True,
                     "leaf_id": f"leaf_{name}", "leaf_grouped": False,
                     "n_bytes": path.stat().st_size,
                     "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return pd.DataFrame(rows), tmp_path


def pair_frame(rows):
    return pd.DataFrame(rows, columns=["i", "j", "distance"])


def info_table(pixels, classes, leaf, grouped, phash=None):
    n = len(pixels)
    return pd.DataFrame({"image_id": [f"i{k}" for k in range(n)], "class_label": classes,
                         "pixel_sha256": pixels, "sha256": pixels, "leaf_id": leaf,
                         "leaf_grouped": grouped, "phash": phash or ["0" * 16] * n})


def test_manifest_validation(dataset):
    manifest, _ = dataset
    eda.check_manifest(manifest)
    with pytest.raises(ValueError):
        eda.check_manifest(manifest.drop(columns="sha256"))
    with pytest.raises(ValueError):
        eda.check_manifest(pd.concat([manifest, manifest.iloc[:1]]))
    with pytest.raises(ValueError):
        eda.check_manifest(manifest.assign(class_label=None))


def test_class_counts_and_imbalance(dataset):
    manifest, _ = dataset
    table = eda.class_summary(manifest)
    assert table["count"].to_dict() == {"A": 3, "B": 2}
    assert table["proportion"].sum() == pytest.approx(1)
    assert table["no_reliable_leaf_id"].to_dict() == {"A": 3, "B": 2}
    assert eda.imbalance_ratio(table["count"]) == pytest.approx(1.5)


def test_histogram_and_intensity():
    array = np.zeros((2, 2, 3), dtype=np.uint8)
    array[0] = (255, 10, 0)
    histogram = eda.channel_histogram(array)
    assert histogram.shape == (3, 256) and (histogram.sum(axis=1) == 4).all()
    assert histogram[0, 255] == 2 and histogram[0, 0] == 2 and histogram[1, 10] == 2
    assert histogram[2, 0] == 4
    mean, std = eda.intensity_stats(array)
    bright = 0.299 * 255 + 0.587 * 10
    assert mean == pytest.approx(bright / 2)
    assert std == pytest.approx(bright / 2)  # population std of two equal halves


def test_pixel_sampling_is_reproducible():
    array = smooth_image(4)
    first = eda.sample_pixels(array, 20, np.random.default_rng(42))
    second = eda.sample_pixels(array, 20, np.random.default_rng(42))
    assert first.shape == (20, 3) and (first == second).all()
    pixels = {tuple(p) for p in array.reshape(-1, 3)}
    assert all(tuple(p) in pixels for p in first)


def test_analysis_finds_exact_duplicates_and_preserves_files(dataset):
    manifest, root = dataset
    before = {p.name: p.read_bytes() for p in root.glob("*.png")}
    results = eda.analyze_images(manifest, root=root, pixels_per_image=5)
    again = eda.analyze_images(manifest, root=root, pixels_per_image=5)
    table = eda.analysis_table(manifest, results)

    assert results["samples"].shape == (25, 3)
    assert (results["samples"] == again["samples"]).all()
    assert results["histograms"].sum() == 5 * 64 * 64 * 3
    assert table["file_unchanged"].all()
    files = eda.duplicate_report(table, "sha256")
    pixels = eda.duplicate_report(table, "pixel_sha256")
    assert files["duplicate_groups"] == 1 and files["redundant_images"] == 1   # i0 = i1
    assert pixels["images_in_groups"] == 3 and pixels["redundant_images"] == 2  # i2 too
    assert pixels["redundant_ratio"] == pytest.approx(2 / 5)
    assert pixels["cross_class_groups"] == 0
    assert table["phash"].str.len().eq(16).all()
    assert table["phash"].iloc[0] == table["phash"].iloc[2] != table["phash"].iloc[3]
    assert {p.name: p.read_bytes() for p in root.glob("*.png")} == before


def test_cache_is_reused_only_when_inputs_match(dataset, tmp_path):
    manifest, root = dataset
    manifest_path = tmp_path / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    out = tmp_path / "out"
    first = eda.load_or_analyze(manifest, manifest_path, out, root)
    second = eda.load_or_analyze(manifest, manifest_path, out, root)
    assert not first["reused"] and second["reused"]
    assert second["table"]["phash"].tolist() == first["table"]["phash"].tolist()
    manifest.assign(extra=1).to_csv(manifest_path, index=False)
    assert not eda.load_or_analyze(manifest, manifest_path, out, root)["reused"]


def test_hamming_distance_and_hex_conversion():
    assert eda.hamming(0b1011, 0b0010) == 2
    values = eda.to_uint64(["ffffffffffffffff", "0000000000000001"])
    assert values.dtype == np.uint64 and eda.hamming(values[0], values[1]) == 63


def test_candidate_search_matches_brute_force():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 2**63, 20, dtype=np.uint64)
    flips = [np.uint64(sum(1 << int(b) for b in rng.choice(64, k, replace=False)))
             for k in rng.integers(0, 10, 100)]
    hashes = np.array([base[k % 20] ^ f for k, f in enumerate(flips)], dtype=np.uint64)
    expected = [(i, j, eda.hamming(hashes[i], hashes[j]))
                for i in range(100) for j in range(i + 1, 100)]
    pairs, counts = eda.candidate_pairs(hashes, 8, chunk=7)
    found = sorted(map(tuple, pairs[["i", "j", "distance"]].to_numpy().tolist()))
    assert found == sorted(p for p in expected if p[2] <= 8) and len(found) > 0
    assert counts.sum() == len(expected)
    assert (counts == np.bincount([d for *_, d in expected], minlength=65)).all()


def test_threshold_boundary_is_inclusive():
    hashes = np.array([0, 0b11111, 0b111111 << 20], dtype=np.uint64)  # 5 and 6 bits from 0
    at_five, _ = eda.candidate_pairs(hashes, 5)
    assert at_five[["i", "j", "distance"]].values.tolist() == [[0, 1, 5]]
    table = info_table(["a", "b", "c"], ["A"] * 3, ["x", "y", "z"], [False] * 3)
    pairs, _ = eda.candidate_pairs(hashes, 8)
    assert eda.related_groups(table, pairs, threshold=4).nunique() == 3
    assert eda.related_groups(table, pairs, threshold=5).nunique() == 2


def test_groups_combine_leaf_pixels_and_phash():
    # i0-i1 reliable leaf, i1-i2 near pair, i3-i4 identical pixels, i5-i6 share an unreliable id
    table = info_table(["a", "b", "c", "d", "d", "e", "f"], ["A"] * 7,
                       ["L", "L", "m", "n", "o", "same", "same"],
                       [True, True, False, False, False, False, False])
    groups = eda.related_groups(table, pair_frame([(1, 2, 4)]), threshold=5)
    assert groups.tolist() == ["g_i0"] * 3 + ["g_i3"] * 2 + ["g_i5", "g_i6"]


def test_missing_leaf_id_never_links_images():
    table = info_table(["a", "b", "c"], ["A"] * 3, [None, None, ""], [True, True, False])
    assert eda.related_groups(table, pair_frame([])).nunique() == 3


def test_group_summary_reports_chaining_and_cross_class():
    # 0 - 4 bits - 4 bits: a chain whose ends are 8 bits apart, with two classes
    hashes = ["0000000000000000", "000000000000000f", "00000000000000ff"]
    table = info_table(["a", "b", "c"], ["A", "A", "B"], ["x", "y", "z"], [False] * 3, hashes)
    pairs, _ = eda.candidate_pairs(eda.to_uint64(table["phash"]), 5)
    described = eda.describe_pairs(pairs, table)
    assert described["same_class"].tolist() == [True, False]
    summary = eda.group_summary(table, eda.related_groups(table, pairs, threshold=5))
    assert summary.loc[0, ["size", "n_classes", "max_distance"]].tolist() == [3, 2, 8]


def test_duplicate_plan_representative_and_label_conflict():
    table = info_table(["same", "same", "same", "clash", "clash", "alone"],
                       ["A", "A", "A", "A", "B", "B"], list("abcdef"),
                       [False, False, True, False, False, False])
    plan = eda.duplicate_plan(table).set_index("image_id")
    # i2 has a reliable leaf_id, so it represents i0 and i1
    assert plan.loc[["i0", "i1", "i2"], "keep"].tolist() == [False, False, True]
    assert (plan.loc[["i0", "i1", "i2"], "representative_id"] == "i2").all()
    assert not plan.loc[["i3", "i4"], "keep"].any()
    assert (plan.loc[["i3", "i4"], "reason"] == "label_conflict").all()
    assert plan.loc["i5", "keep"] and plan.loc["i5", "reason"] == "unique"
    shuffled = eda.duplicate_plan(table.sample(frac=1, random_state=1)).set_index("image_id")
    pd.testing.assert_frame_equal(plan, shuffled)
    assert eda.duplicate_report(table, "pixel_sha256")["cross_class_groups"] == 1
    summary = eda.retained_summary(plan.reset_index())
    assert summary["retained"] == 2 and summary["excluded"] == 4
    assert not summary["meets_requirements"]
