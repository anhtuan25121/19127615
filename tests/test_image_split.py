"""Unit tests for src/image/split.py on small synthetic tables (not real results)."""
import numpy as np
import pandas as pd
import pytest

from src.image import eda
from src.image import split as sp


def make_t20(per_class=60):
    """Three classes; consecutive pairs form a group; two redundant exact copies."""
    rows = []
    for c, label in enumerate("ABC"):
        for k in range(per_class):
            image_id = f"{label}{k:03d}"
            rows.append({"image_id": image_id, "path": f"data/{image_id}.jpg", "class_label": label,
                         "leaf_id": f"{label}::leaf_{k // 2}", "leaf_grouped": c != 2,
                         "pixel_sha256": image_id, "sha256": image_id,
                         "phash": f"{c * per_class + k:016x}"})
    table = pd.DataFrame(rows)
    table.loc[1, ["pixel_sha256", "sha256"]] = "A000"
    table.loc[3, ["pixel_sha256", "sha256"]] = "A002"
    pairs = pd.DataFrame(columns=["i", "j", "distance"], dtype=int)
    group_id = eda.related_groups(table, pairs)
    return table, group_id, eda.duplicate_plan(table)


def make_split():
    table, group_id, plan = make_t20()
    retained = sp.retained_table(table, plan, group_id)
    retained["split"] = sp.stratified_group_split(retained)
    return retained, plan


def no_pairs():
    return pd.DataFrame(columns=["image_id_a", "image_id_b", "distance"])


def test_retained_images_exclude_duplicates():
    retained, plan = make_split()
    assert len(retained) == 178 and retained["image_id"].is_unique
    assert not set(plan.loc[~plan["keep"], "image_id"]) & set(retained["image_id"])


def test_split_is_deterministic_and_order_independent():
    retained, _ = make_split()
    data = retained.drop(columns="split")
    again = sp.stratified_group_split(data)
    shuffled = sp.stratified_group_split(data.sample(frac=1, random_state=3))
    assert (again == retained["split"]).all()
    assert (shuffled.sort_index() == retained["split"]).all()


def test_groups_stay_together_and_classes_are_covered():
    retained, plan = make_split()
    assert (retained.groupby("group_id")["split"].nunique() == 1).all()
    counts, proportions = sp.split_distribution(retained)
    assert (counts[list(sp.SPLITS)] > 0).all().all()
    assert proportions.sum().round(9).eq(1).all()
    shares = retained["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.05)
    assert not any(sp.overlap_report(retained, no_pairs(), plan).values())


def test_overlap_detection_finds_each_kind_of_leak():
    retained, plan = make_split()
    broken = retained.copy()
    first = broken[broken["group_id"].duplicated(keep=False) & broken["leaf_grouped"]].index[0]
    broken.loc[first, "split"] = "test" if broken.loc[first, "split"] != "test" else "train"
    report = sp.overlap_report(broken, no_pairs(), plan)
    assert report["groups_across_splits"] == 1 and report["reliable_leaf_ids_across_splits"] == 1

    train_id = retained.loc[retained["split"] == "train", "image_id"].iloc[0]
    test_id = retained.loc[retained["split"] == "test", "image_id"].iloc[0]
    near = pd.DataFrame({"image_id_a": [train_id], "image_id_b": [test_id], "distance": [4]})
    assert sp.overlap_report(retained, near, plan)["near_pairs_across_splits"] == 1
    assert sp.overlap_report(retained, near.assign(distance=6), plan)["near_pairs_across_splits"] == 0

    same = retained.copy()
    same.loc[same["image_id"].isin([train_id, test_id]), "pixel_sha256"] = "x"
    assert sp.overlap_report(same, no_pairs(), plan)["pixel_hashes_across_splits"] == 1
    doubled = pd.concat([retained, retained.iloc[:1]])
    assert sp.overlap_report(doubled, no_pairs(), plan)["repeated_image_id"] == 1


def test_missing_leaf_id_is_not_counted_as_shared():
    table = pd.DataFrame({"split": ["train", "test", "val"]})
    assert sp.spanning(table, [None, None, None]) == 0
    assert sp.spanning(table, ["a", "a", "b"]) == 1


def test_checksum_and_frozen_file(tmp_path):
    retained, _ = make_split()
    assert sp.checksum(retained) == sp.checksum(retained.sample(frac=1, random_state=0))
    changed = retained.copy()
    changed.loc[changed.index[0], "split"] = "other"
    assert sp.checksum(changed) != sp.checksum(retained)

    path = tmp_path / "split_manifest.csv"
    path.write_bytes(sp.manifest_text(retained).encode("utf-8"))
    loaded = sp.load_split(tmp_path, expected_sha256=sp.checksum(retained))
    assert list(loaded.columns) == sp.COLUMNS and len(loaded) == len(retained)
    with pytest.raises(ValueError):
        sp.load_split(tmp_path, expected_sha256="0" * 64)
    with pytest.raises(FileNotFoundError):
        sp.load_split(tmp_path / "nothing")


def test_parse_leaf_names():
    names = ["GH_HL Leaf 482.2.JPG", "GHLB_PS Leaf 23.5 Day 13.jpg", "GHLB2 Leaf 8677.JPG",
             "PSU_CG 2169.JPG", None]
    parts = sp.parse_leaf_names(names)
    assert parts["prefix"].tolist()[:3] == ["GH_HL", "GHLB_PS", "GHLB2"]
    assert parts["number"].tolist()[:3] == [482, 23, 8677]
    assert parts["number"].iloc[3:].isna().all()
    table = pd.DataFrame({"leaf_id": ["C::uuid___GH_HL Leaf 1.JPG", "C::leaf_2"],
                          "leaf_grouped": [False, True]})
    names = sp.source_names(table)
    assert names.iloc[0] == "GH_HL Leaf 1.JPG" and pd.isna(names.iloc[1])


def test_name_key_validation():
    # the number is a running image counter: never shared inside a reference leaf
    counter = sp.validate_name_keys([1, 2, 3, 4], ["a", "a", "b", "b"])
    assert counter["share_same_leaf_with_same_key"] == 0 and counter["same_key_pairs"] == 0
    # the number is the leaf id
    good = sp.validate_name_keys([7, 7, 8, 8], ["a", "a", "b", "b"])
    assert good["share_same_leaf_with_same_key"] == 1 and good["share_same_key_with_same_leaf"] == 1
    # one number reused for two leaves (collision)
    clash = sp.validate_name_keys([7, 7], ["a", "b"])
    assert clash["share_same_key_with_same_leaf"] == 0
    # no reference value: nothing can be validated
    none = sp.validate_name_keys([7, 7], [None, None])
    assert none["compared_images"] == 0 and np.isnan(none["share_same_key_with_same_leaf"])


def name_table(rows):
    """rows: (file name, reliable leaf id?, class label)."""
    return pd.DataFrame({
        "image_id": [f"i{k:02d}" for k in range(len(rows))],
        "leaf_id": [f"{label}::uuid___{name}" for name, _, label in rows],
        "leaf_grouped": [reliable for _, reliable, _ in rows]})


def test_precaution_keys_use_only_allowed_namespaces():
    table = name_table([
        ("GH_HL Leaf 170.JPG", False, "Late blight"),
        ("GH_HL Leaf 170.2.JPG", False, "healthy"),          # same key in another class
        ("GHLB Leaf 18 Day 6.jpg", False, "Late blight"),
        ("GHLB_PS Leaf 18 Day 6.jpg", False, "Late blight"),  # shares the GHLB namespace
        ("GHLB2 Leaf 119.JPG", False, "Late blight"),
        ("GHLB2ES Leaf 119.JPG", False, "Late blight"),       # separate namespace
        ("UF.GRC_BS_Lab Leaf 0001.JPG", False, "Bacterial spot"),  # image counter
        ("PSU_CG 2169.JPG", False, "Late blight"),
        ("GH_HL Leaf 380.1JPG.JPG", False, "healthy"),
    ])
    keys = sp.precaution_keys(table)
    assert keys.iloc[:2].tolist() == ["GH_HL:170", "GH_HL:170"]
    assert keys.iloc[2:6].tolist() == ["GHLB:18", "GHLB:18", "GHLB2:119", "GHLB2ES:119"]
    assert keys.iloc[6:8].isna().all()
    assert keys.iloc[8] == "GH_HL:380"
    # an image with a verified leaf id never gets a precautionary key
    assert sp.precaution_keys(name_table([("GH_HL Leaf 1.JPG", True, "healthy")])).isna().all()


def test_merge_groups_unions_old_groups_and_keys():
    table = pd.DataFrame({"image_id": ["a", "b", "c", "d", "e"]})
    old = pd.Series(["g1", "g1", "g2", "g3", "g4"])
    keys = pd.Series([np.nan, "GHLB:1", "GHLB:1", np.nan, np.nan], dtype=object)
    merged = sp.merge_groups(table, old, keys)
    assert merged.iloc[:3].nunique() == 1 and merged.iloc[0] == "g_a"
    assert merged.nunique() == 3  # missing keys never join images


def test_filename_keys_across_splits_are_detected():
    retained, plan = make_split()
    train_row = retained.index[retained["split"] == "train"][0]
    test_row = retained.index[retained["split"] == "test"][0]
    leaked = retained.copy()
    leaked.loc[[train_row, test_row], "precaution_key"] = "GHLB:1"
    assert sp.overlap_report(retained, no_pairs(), plan)["filename_keys_across_splits"] == 0
    assert sp.overlap_report(leaked, no_pairs(), plan)["filename_keys_across_splits"] == 1


def test_feasibility_gate():
    retained, _ = make_split()
    result = sp.feasibility(retained)
    assert result["largest_group"] == 2 and result["largest_group_ok"]
    assert result["all_classes_in_every_split"]
    giant = retained.copy()
    giant.loc[giant["class_label"] == "A", "group_id"] = "one"
    result = sp.feasibility(giant)
    assert result["largest_group"] > sp.MAX_GROUP_SIZE and not result["largest_group_ok"]
    missing = retained[~((retained["class_label"] == "A") & (retained["split"] == "test"))]
    assert not sp.feasibility(missing)["all_classes_in_every_split"]
