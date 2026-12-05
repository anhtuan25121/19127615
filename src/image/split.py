"""Frozen group-aware train/validation/test split (tasks T21/T21B, requirement B2).

Uses the duplicate plan and related-image groups of T20 without changing them,
then merges precautionary groups from file names (T21B). Those file-name groups
are NOT verified physical leaves.
All later image experiments (T22-T27) must call load_split().

Command line (from the project root), rebuilds the split and checks it:
    python -m src.image.split
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src import config
from src.data_loader import download_file, prepare_images, sha256_file, write_text_atomic
from src.image import eda

SPLITS = ("train", "val", "test")
N_FOLDS, VAL_FOLDS, TEST_FOLDS = 20, 3, 3  # 70 / 15 / 15
COLUMNS = ["image_id", "path", "class_label", "group_id", "leaf_verified",
           "precaution_key", "split"]
SPLIT_DIR = config.PROCESSED_DIR / "image" / "split"
# SHA-256 of split_manifest.csv. A different value means the split changed.
FROZEN_SHA256 = "e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3"
# T21 split without file-name groups, never committed. Replaced because of a
# metadata-based leakage concern, not because of classifier results.
REPLACED_SHA256 = "56ecac1b37a0233ee02e50b05fee5e50399b564735c18ae84663bc83049f591f"
# T20 results that this task must reproduce.
T20_EXPECTED = {"retained": 18146, "groups": 9538, "largest_group": 8}
# Feasibility of the conservative grouping, judged on metadata and balance only.
MAX_GROUP_SIZE = 50
MAX_PROPORTION_DEVIATION = 0.01  # class share in a split vs in all images
MAX_SHARE_DEVIATION = 0.01       # split size vs 70 / 15 / 15
TARGET_SHARES = {"train": 0.70, "val": 0.15, "test": 0.15}

# Allow-list: file-name prefix -> namespace of its leaf numbers. Prefixes not
# listed (for example UF.GRC_BS_Lab, where the number counts images) are ignored.
NAMESPACES = {
    "GH_HL": "GH_HL",      # also two files filed under Late blight
    "GHLB": "GHLB",
    "GHLB_PS": "GHLB",     # same leaves as GHLB with the background removed
    "GHLB2": "GHLB2",
    "GHLB2ES": "GHLB2ES",  # kept apart: number 119 shows two different leaves
}

# "<prefix> Leaf 28.2 Day 13.jpg": number 28, optional view .2 and day 13
NAME_PATTERN = (r"^(?P<prefix>.*?) ?[Ll]eaf (?P<number>\d+)(?:\.\d+(?:JPG)?)?"
                r"(?: [Dd]ay \d+)? ?\.(?:JPG|jpg|jpeg|JPG\.JPG)$")


# ---------------------------------------------------------------- T20 inputs
def load_t20(output_dir=eda.OUTPUT_DIR):
    """Rebuild the T20 tables with the T20 functions and compare with the saved ones.

    Missing or different artifacts are written again. Returns a dict.
    """
    manifest, report = prepare_images("full")
    eda.check_manifest(manifest)
    results = eda.load_or_analyze(manifest, config.PROJECT_ROOT / report["manifest"],
                                  out_dir=output_dir)
    table = eda.analysis_table(manifest, results)
    raw_pairs, _ = eda.candidate_pairs(eda.to_uint64(table["phash"]), max(eda.SENSITIVITY))
    pairs = eda.describe_pairs(raw_pairs, table)
    plan = eda.duplicate_plan(table)
    group_id = eda.related_groups(table, raw_pairs, eda.THRESHOLD)

    saved = Path(output_dir) / "related_groups.csv"
    matches = saved.exists()
    if matches:
        old = pd.read_csv(saved).set_index("image_id")
        now = pd.DataFrame({"group_id": group_id.to_numpy(), "keep": plan["keep"].to_numpy()},
                           index=table["image_id"].to_numpy())
        matches = (len(old) == len(now)
                   and old.reindex(now.index)[["group_id", "keep"]].equals(
                       now.set_axis(old.reindex(now.index).index)))
    if not matches:
        eda.save_artifacts(output_dir, eda.class_summary(manifest), table, pairs, plan, group_id)
    return {"manifest": manifest, "report": report, "table": table, "pairs": pairs,
            "plan": plan, "group_id": group_id, "saved_artifacts_matched": bool(matches)}


def retained_table(table, plan, group_id):
    """Images kept after removing confirmed duplicates, sorted by image_id.

    Adds the group id, whether the leaf identity is verified, and the
    precautionary file-name key (missing for most images).
    """
    out = table[["image_id", "path", "class_label", "leaf_id", "leaf_grouped",
                 "pixel_sha256"]].copy()
    out["group_id"] = np.asarray(group_id)
    out["leaf_verified"] = table["leaf_grouped"].astype(bool).to_numpy()
    out["precaution_key"] = precaution_keys(table).to_numpy()
    keep = out["image_id"].map(plan.set_index("image_id")["keep"])
    return out[keep.astype(bool)].sort_values("image_id").reset_index(drop=True)


# ---------------------------------------------------------------- filename metadata
def source_names(table):
    """Original file name stored after the last '___' of a synthetic leaf_id."""
    reliable = table["leaf_grouped"].astype(bool)
    return table["leaf_id"].astype(str).str.split("___").str[-1].where(~reliable)


def parse_leaf_names(names):
    """Prefix (naming source) and number from file names containing 'Leaf <n>'."""
    parts = pd.Series(names, dtype="object").str.extract(NAME_PATTERN)
    parts["number"] = pd.to_numeric(parts["number"]).astype("Int64")
    return parts


def precaution_keys(table):
    """"namespace:number" for allow-listed file names, missing otherwise.

    The class label, the view suffix (.1) and "Day <d>" are not part of the key.
    """
    parts = parse_leaf_names(source_names(table))
    space = parts["prefix"].map(NAMESPACES)
    keys = space + ":" + parts["number"].astype("string")
    return keys.astype(object).where(space.notna() & parts["number"].notna()).rename(
        "precaution_key").set_axis(table.index)


def merge_groups(table, group_id, keys):
    """Union of existing groups and shared keys (connected components).

    Missing keys link nothing. `table` must be sorted by image_id; the new id
    names the smallest member.
    """
    positions = pd.Series(np.arange(len(table)))
    edges = []
    for labels in (group_id, keys):
        for members in positions.groupby(pd.Series(np.asarray(labels, dtype=object))).agg(list):
            edges.extend((members[0], other) for other in members[1:])
    ids = table["image_id"].to_numpy()
    components = eda.connected_components(len(table), edges)
    return pd.Series([f"g_{ids[c]}" for c in components], index=table.index, name="group_id")


def validate_name_keys(name_key, reference_leaf):
    """Does the number in a file name agree with a reference physical-leaf id?

    Only images having both values are compared, pairwise:
    share_same_leaf_with_same_key - of pairs from one reference leaf, how many
                                    share the name key (low: key is not a leaf id);
    share_same_key_with_same_leaf - of pairs sharing a name key, how many are
                                    from one reference leaf.
    """
    frame = pd.DataFrame({"key": np.asarray(name_key, dtype=object),
                          "leaf": np.asarray(reference_leaf, dtype=object)}).dropna()

    def pairs_within(columns):
        sizes = frame.groupby(columns).size()
        return int((sizes * (sizes - 1) // 2).sum())

    same_leaf, same_key = pairs_within("leaf"), pairs_within("key")
    both = pairs_within(["key", "leaf"])
    return {"compared_images": len(frame), "same_leaf_pairs": same_leaf,
            "same_key_pairs": same_key,
            "share_same_leaf_with_same_key": both / same_leaf if same_leaf else np.nan,
            "share_same_key_with_same_leaf": both / same_key if same_key else np.nan}


def load_leafmaps(raw_dir=None):
    """Download (once) the pinned upstream leaf maps. Columns: file, name, leaf."""
    raw_dir = Path(raw_dir or config.RAW_DIR / "leafmaps")
    frames = []
    for file, (size, sha256) in config.LEAFMAP_FILES.items():
        download_file(config.LEAFMAP_BASE_URL + file, raw_dir / file, size, sha256)
        frame = pd.read_csv(raw_dir / file)
        frames.append(pd.DataFrame({"file": file.removesuffix(".csv"),
                                    "name": frame["File Name"].str.strip(),
                                    "leaf": frame["Leaf #"].astype(float)}))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- split
def stratified_group_split(table, seed=config.SEED, n_folds=N_FOLDS, val_folds=VAL_FOLDS,
                           test_folds=TEST_FOLDS):
    """One StratifiedGroupKFold pass into n_folds; whole folds form test and val.

    A group is in exactly one fold, so it can never be in two splits.
    `table` is sorted by image_id first, so the result does not depend on order.
    """
    ordered = table.sort_values("image_id")
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    split = np.full(len(ordered), "train", dtype=object)
    folds = splitter.split(ordered, ordered["class_label"], ordered["group_id"])
    for fold, (_, members) in enumerate(folds):
        if fold < test_folds:
            split[members] = "test"
        elif fold < test_folds + val_folds:
            split[members] = "val"
    return pd.Series(split, index=ordered.index, name="split").reindex(table.index)


def split_distribution(table):
    """(counts, proportions) of classes per split, plus the 'all' column."""
    counts = pd.crosstab(table["class_label"], table["split"]).reindex(
        columns=list(SPLITS), fill_value=0)
    counts["all"] = counts.sum(axis=1)
    return counts, counts / counts.sum()


def spanning(table, key):
    """Number of non-missing `key` values that occur in more than one split."""
    frame = pd.DataFrame({"key": np.asarray(key, dtype=object),
                          "split": table["split"].to_numpy()}).dropna()
    return int((frame.groupby("key")["split"].nunique() > 1).sum())


def overlap_report(table, pairs, plan, threshold=eda.THRESHOLD):
    """Counts of detected cross-split overlap. Every value should be zero."""
    split_of = table.drop_duplicates("image_id").set_index("image_id")["split"]
    near = pairs[pairs["distance"] <= threshold]
    a, b = near["image_id_a"].map(split_of), near["image_id_b"].map(split_of)
    reliable = table["leaf_grouped"].astype(bool)
    excluded = set(plan.loc[~plan["keep"], "image_id"])
    return {
        "repeated_image_id": int(table["image_id"].duplicated().sum()),
        "retained_images_missing": len(set(plan.loc[plan["keep"], "image_id"])
                                       - set(table["image_id"])),
        "excluded_images_present": len(excluded & set(table["image_id"])),
        "reliable_leaf_ids_across_splits": spanning(table, table["leaf_id"].where(reliable)),
        "groups_across_splits": spanning(table, table["group_id"]),
        "pixel_hashes_across_splits": spanning(table, table["pixel_sha256"]),
        "near_pairs_across_splits": int((a.notna() & b.notna() & (a != b)).sum()),
        "filename_keys_across_splits": spanning(table, table["precaution_key"]),
    }


def feasibility(table):
    """Checks of a split candidate that use no classifier result."""
    counts, proportions = split_distribution(table)
    deviation = proportions[list(SPLITS)].sub(proportions["all"], axis=0).abs().max().max()
    shares = table["split"].value_counts(normalize=True)
    share_deviation = max(abs(shares.get(s, 0) - TARGET_SHARES[s]) for s in SPLITS)
    largest = int(table["group_id"].value_counts().max())
    return {"largest_group": largest, "largest_group_ok": largest <= MAX_GROUP_SIZE,
            "all_classes_in_every_split": bool((counts[list(SPLITS)] > 0).all().all()),
            "max_proportion_deviation": float(deviation),
            "proportions_ok": bool(deviation <= MAX_PROPORTION_DEVIATION),
            "max_share_deviation": float(share_deviation),
            "shares_ok": bool(share_deviation <= MAX_SHARE_DEVIATION)}


def manifest_text(table):
    """Canonical CSV text of the split manifest: fixed columns, order and newlines."""
    return table.sort_values("image_id")[COLUMNS].to_csv(index=False, lineterminator="\n")


def checksum(table):
    return hashlib.sha256(manifest_text(table).encode("utf-8")).hexdigest()


def split_info(table, report):
    """Provenance stored next to the manifest."""
    return {"seed": config.SEED, "dataset": config.IMAGE_REPO,
            "revision": config.IMAGE_REVISION,
            "duplicate_policy": "T20: drop redundant identical-pixel copies",
            "grouping_policy": f"verified leaf_id + identical pixels + pHash d<={eda.THRESHOLD}, "
                               "plus precautionary file-name keys (not verified leaves)",
            "namespaces": NAMESPACES,
            "replaced_split_sha256": REPLACED_SHA256,
            "algorithm": f"StratifiedGroupKFold(n_splits={N_FOLDS}, shuffle=True), "
                         f"folds 0-{TEST_FOLDS - 1} test, next {VAL_FOLDS} val, rest train",
            "source_manifest": report["manifest"],
            "images": {s: int((table["split"] == s).sum()) for s in SPLITS},
            "groups": {s: int(table.loc[table["split"] == s, "group_id"].nunique())
                       for s in SPLITS},
            "sha256": checksum(table)}


def build_split(t20=None, out_dir=SPLIT_DIR, expected_sha256=FROZEN_SHA256):
    """Create the split from the T20 tables, check it and save it."""
    t20 = t20 or load_t20()
    old = retained_table(t20["table"], t20["plan"], t20["group_id"])
    found = {"retained": len(old), "groups": old["group_id"].nunique(),
             "largest_group": int(old["group_id"].value_counts().max())}
    if found != T20_EXPECTED:
        raise ValueError(f"T20 results changed: {found}, expected {T20_EXPECTED}")
    merged = merge_groups(t20["table"], t20["group_id"], precaution_keys(t20["table"]))
    table = retained_table(t20["table"], t20["plan"], merged)
    table["split"] = stratified_group_split(table)
    if any(overlap_report(table, t20["pairs"], t20["plan"]).values()):
        raise ValueError("Overlap between splits")
    checks = feasibility(table)
    if not all(value for name, value in checks.items() if name.endswith(("_ok", "_split"))):
        raise ValueError(f"Grouping is not feasible: {checks}")
    for name in SPLITS:
        if table.loc[table["split"] == name, "class_label"].nunique() != len(config.IMAGE_CLASSES):
            raise ValueError(f"A class is missing from {name}")
    info = split_info(table, t20["report"])
    if expected_sha256 and info["sha256"] != expected_sha256:
        raise ValueError(f"Split differs from the frozen one: {info['sha256']}")
    out_dir = Path(out_dir)
    write_text_atomic(out_dir / "split_manifest.csv", manifest_text(table))
    write_text_atomic(out_dir / "split_config.json", json.dumps(info, indent=2))
    return table, info


def load_split(out_dir=SPLIT_DIR, expected_sha256=FROZEN_SHA256):
    """The frozen split manifest. Fails if the file is not the frozen version."""
    path = Path(out_dir) / "split_manifest.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run: python -m src.image.split")
    if expected_sha256 and sha256_file(path) != expected_sha256:
        raise ValueError("split_manifest.csv does not match the frozen checksum")
    return pd.read_csv(path)


def main():
    table, info = build_split()
    counts, _ = split_distribution(table)
    print(counts.to_string())
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
