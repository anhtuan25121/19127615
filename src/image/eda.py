"""Image EDA, exact duplicates and perceptual hashing (task T20, requirement B1).

Only describes the dataset and prepares duplicate/group metadata for T21.
No split, no model, no change to any image file.

Command line (from the project root), rebuilds every artifact:
    python -m src.image.eda
    python -m src.image.eda --recompute     # ignore the cached per-image results
"""
import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import imagehash
import numpy as np
import pandas as pd
import PIL
from PIL import Image

from src import config
from src.data_loader import prepare_images, sha256_file, write_text_atomic

CHANNELS = ("R", "G", "B")
LUMA = np.array([0.299, 0.587, 0.114])  # ITU-R BT.601 luminance weights
HASH_SIZE = 8                            # 8 x 8 = 64-bit pHash
THRESHOLD = 5                            # proposed near-duplicate candidate threshold
SENSITIVITY = (2, 5, 8)
IMBALANCE_LIMIT = 3.0                    # instructor threshold
PIXELS_PER_IMAGE = 10                    # pixel sample used by the KDE
ANALYSIS_VERSION = 1                     # change when the per-image computation changes
OUTPUT_DIR = config.PROCESSED_DIR / "image" / "eda_full"


# ---------------------------------------------------------------- manifest and classes
def check_manifest(manifest):
    """Fail on missing columns, repeated identifiers or missing key values."""
    needed = ["image_id", "path", "class_label", "width", "height", "mode", "valid",
              "leaf_id", "leaf_grouped", "n_bytes", "sha256"]
    absent = [column for column in needed if column not in manifest.columns]
    if absent:
        raise ValueError(f"Manifest is missing columns: {absent}")
    for column in ("image_id", "path"):
        if manifest[column].duplicated().any():
            raise ValueError(f"Repeated {column} in manifest")
    if manifest[["image_id", "path", "class_label", "sha256"]].isna().any().any():
        raise ValueError("Missing identifier, path, class or SHA-256")


def class_summary(manifest):
    """Count and proportion of valid images per class, largest first."""
    valid = manifest[manifest["valid"]]
    reliable = valid["leaf_grouped"].astype(bool) & valid["leaf_id"].notna()
    table = pd.DataFrame({
        "count": valid.groupby("class_label").size(),
        "reliable_leaf_id": reliable.groupby(valid["class_label"]).sum(),
    })
    table["no_reliable_leaf_id"] = table["count"] - table["reliable_leaf_id"]
    table["proportion"] = table["count"] / table["count"].sum()
    return table.sort_values("count", ascending=False)


def imbalance_ratio(counts):
    """Largest class count divided by smallest class count."""
    return float(max(counts) / min(counts))


# ---------------------------------------------------------------- per-image computations
def channel_histogram(array):
    """(3, 256) pixel counts of an RGB uint8 array, one bin per intensity value."""
    return np.stack([np.bincount(array[..., c].ravel(), minlength=256) for c in range(3)])


def intensity_stats(array):
    """Mean and population standard deviation (ddof=0) of the luminance."""
    gray = array.reshape(-1, 3).astype(np.float64) @ LUMA
    return float(gray.mean()), float(gray.std())


def sample_pixels(array, k, rng):
    """k pixels of one image, uniformly without replacement. Shape (k, 3)."""
    pixels = array.reshape(-1, 3)
    return pixels[rng.choice(len(pixels), size=k, replace=False)]


def file_hash(data):
    """SHA-256 of the file bytes."""
    return hashlib.sha256(data).hexdigest()


def pixel_hash(array):
    """SHA-256 of the decoded array and its shape: same value = same pixels."""
    digest = hashlib.sha256(str(array.shape).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def phash_hex(image, hash_size=HASH_SIZE):
    """DCT perceptual hash (ImageHash) as a hexadecimal string."""
    return str(imagehash.phash(image, hash_size=hash_size))


def to_uint64(hex_values):
    """Hexadecimal 64-bit hashes to a uint64 array."""
    return np.array([int(value, 16) for value in hex_values], dtype=np.uint64)


def hamming(a, b):
    """Number of different bits between two integer hashes."""
    return (int(a) ^ int(b)).bit_count()


def analyze_images(manifest, root=config.PROJECT_ROOT, pixels_per_image=PIXELS_PER_IMAGE,
                   seed=config.SEED):
    """One pass over every valid image, one image in memory at a time.

    Returns a dict with the per-image table, per-class RGB histograms
    (classes x 3 x 256), the pixel sample for the KDE and timings.
    Images are processed in image_id order so the sample is reproducible.
    """
    valid = manifest[manifest["valid"]].sort_values("image_id").reset_index(drop=True)
    classes = sorted(valid["class_label"].unique())
    histograms = np.zeros((len(classes), 3, 256), dtype=np.int64)
    samples = np.empty((len(valid) * pixels_per_image, 3), dtype=np.uint8)
    sample_class = np.repeat(valid["class_label"].map(classes.index).to_numpy(np.int8),
                             pixels_per_image)
    rng = np.random.default_rng(seed)
    seconds = dict.fromkeys(("read_decode", "statistics", "hashing"), 0.0)
    rows = []
    for i, row in enumerate(valid.itertuples(index=False)):
        t0 = time.perf_counter()
        data = (Path(root) / row.path).read_bytes()
        with Image.open(io.BytesIO(data)) as source:
            image = source.convert("RGB")
        array = np.asarray(image)
        t1 = time.perf_counter()
        histogram = channel_histogram(array)
        histograms[classes.index(row.class_label)] += histogram
        mean, std = intensity_stats(array)
        channel_mean = histogram @ np.arange(256) / histogram.sum(axis=1)
        samples[i * pixels_per_image:(i + 1) * pixels_per_image] = sample_pixels(
            array, pixels_per_image, rng)
        t2 = time.perf_counter()
        record = {"image_id": row.image_id, "class_label": row.class_label,
                  "path": row.path, "width": image.width, "height": image.height,
                  "mean_intensity": mean, "std_intensity": std,
                  **{f"mean_{name}": float(channel_mean[c]) for c, name in enumerate(CHANNELS)},
                  "sha256": file_hash(data), "pixel_sha256": pixel_hash(array),
                  "phash": phash_hex(image)}
        record["file_unchanged"] = record["sha256"] == row.sha256
        t3 = time.perf_counter()
        rows.append(record)
        seconds["read_decode"] += t1 - t0
        seconds["statistics"] += t2 - t1
        seconds["hashing"] += t3 - t2
    return {"table": pd.DataFrame(rows), "classes": classes, "histograms": histograms,
            "samples": samples, "sample_class": sample_class, "seconds": seconds}


def analysis_key(manifest_path):
    """Everything that must match before cached per-image results are reused."""
    return {"manifest_sha256": sha256_file(manifest_path), "version": ANALYSIS_VERSION,
            "hash_size": HASH_SIZE, "pixels_per_image": PIXELS_PER_IMAGE, "seed": config.SEED,
            "luma": LUMA.tolist(), "imagehash": imagehash.__version__,
            "pillow": PIL.__version__}


def load_or_analyze(manifest, manifest_path, out_dir=OUTPUT_DIR, root=config.PROJECT_ROOT,
                    recompute=False):
    """analyze_images with a cache. results["reused"] says which path was taken."""
    out_dir = Path(out_dir)
    stats_path, arrays_path = out_dir / "image_stats.csv", out_dir / "pixel_arrays.npz"
    meta_path = out_dir / "meta.json"
    key = analysis_key(manifest_path)
    if not recompute and all(p.exists() for p in (stats_path, arrays_path, meta_path)):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("key") == key and meta.get("stats_sha256") == sha256_file(stats_path)
                and meta.get("arrays_sha256") == sha256_file(arrays_path)):
            with np.load(arrays_path) as arrays:
                return {"table": pd.read_csv(stats_path, dtype={"phash": str}),
                        "classes": meta["classes"], "histograms": arrays["histograms"],
                        "samples": arrays["samples"], "sample_class": arrays["sample_class"],
                        "seconds": meta["seconds"], "reused": True}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.unlink(missing_ok=True)  # unfinished until meta is written again
    results = analyze_images(manifest, root)
    write_text_atomic(stats_path, results["table"].to_csv(index=False, lineterminator="\n"))
    np.savez_compressed(arrays_path, histograms=results["histograms"],
                        samples=results["samples"], sample_class=results["sample_class"])
    write_text_atomic(meta_path, json.dumps(
        {"key": key, "classes": results["classes"], "seconds": results["seconds"],
         "stats_sha256": sha256_file(stats_path),
         "arrays_sha256": sha256_file(arrays_path)}, indent=2))
    return {**results, "reused": False}


# ---------------------------------------------------------------- exact duplicates
def duplicate_report(table, column):
    """Counts for images sharing the same value of `column` (sha256 or pixel_sha256)."""
    groups = table.groupby(column)
    sizes = groups.size()
    repeated = sizes[sizes > 1]
    labels = groups["class_label"].nunique()
    n = len(table)
    return {"images": n,
            "unique_hashes": int(len(sizes)),
            "duplicate_groups": int(len(repeated)),
            "images_in_groups": int(repeated.sum()),
            "redundant_images": int((repeated - 1).sum()),
            "redundant_ratio": float((repeated - 1).sum() / n),  # denominator: all images
            "in_group_ratio": float(repeated.sum() / n),
            "cross_class_groups": int((labels > 1).sum())}


def duplicate_plan(table):
    """Keep/exclude decision for identical decoded images (confirmed duplicates).

    Same class: keep one representative, preferring a reliable leaf_id and then
    the smallest image_id. Different classes: the true label is unknown, so
    every copy is excluded. Nothing is deleted from disk.
    """
    plan = table[["image_id", "class_label", "sha256", "pixel_sha256"]].copy()
    plan["keep"] = True
    plan["reason"] = "unique"
    plan["representative_id"] = plan["image_id"]
    order = table.assign(unreliable=~table["leaf_grouped"].astype(bool))
    for _, group in order.groupby("pixel_sha256"):
        if len(group) == 1:
            continue
        ids = group.sort_values(["unreliable", "image_id"])["image_id"].tolist()
        members = plan["image_id"].isin(ids)
        if group["class_label"].nunique() > 1:
            plan.loc[members, ["keep", "reason", "representative_id"]] = [False, "label_conflict", ""]
        else:
            plan.loc[members, "representative_id"] = ids[0]
            plan.loc[members, ["keep", "reason"]] = [False, "exact_duplicate"]
            plan.loc[plan["image_id"] == ids[0], ["keep", "reason"]] = [True, "representative"]
    return plan.sort_values("image_id").reset_index(drop=True)


# ---------------------------------------------------------------- near-duplicate search
def candidate_pairs(hashes, max_distance, chunk=512):
    """Exact search of all pairs i < j with Hamming distance <= max_distance.

    Compares `chunk` hashes at a time with all later hashes, so no N x N matrix
    is stored. Also returns the number of pairs at every distance 0..64.
    """
    hashes = np.asarray(hashes, dtype=np.uint64)
    distance_counts = np.zeros(65, dtype=np.int64)
    found = []
    for start in range(0, len(hashes), chunk):
        block = hashes[start:start + chunk]
        distances = np.bitwise_count(block[:, None] ^ hashes[None, start:])
        later = np.arange(distances.shape[1])[None, :] > np.arange(len(block))[:, None]
        distance_counts += np.bincount(distances[later], minlength=65)
        rows, cols = np.nonzero(later & (distances <= max_distance))
        found.append(np.column_stack([rows + start, cols + start, distances[rows, cols]]))
    pairs = np.vstack(found) if found else np.empty((0, 3), dtype=np.int64)
    return pd.DataFrame(pairs.astype(np.int64), columns=["i", "j", "distance"]), distance_counts


def describe_pairs(pairs, table):
    """Add identifiers, classes and leaf information to (i, j) positions of `table`."""
    ids, labels = table["image_id"].to_numpy(), table["class_label"].to_numpy()
    reliable = table["leaf_grouped"].astype(bool).to_numpy() & table["leaf_id"].notna().to_numpy()
    leaf = table["leaf_id"].astype(object).fillna("").to_numpy()
    pixels = table["pixel_sha256"].to_numpy()
    i, j = pairs["i"].to_numpy(), pairs["j"].to_numpy()
    out = pairs.copy()
    out["image_id_a"], out["image_id_b"] = ids[i], ids[j]
    out["class_a"], out["class_b"] = labels[i], labels[j]
    out["same_class"] = labels[i] == labels[j]
    out["both_reliable_leaf"] = reliable[i] & reliable[j]
    out["same_reliable_leaf"] = reliable[i] & reliable[j] & (leaf[i] == leaf[j])
    out["same_pixels"] = pixels[i] == pixels[j]
    return out


# ---------------------------------------------------------------- grouping
def connected_components(n, edges):
    """Union-find. Returns for every node the smallest node of its component."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        root_a, root_b = find(int(a)), find(int(b))
        if root_a != root_b:
            parent[max(root_a, root_b)] = min(root_a, root_b)
    return np.array([find(x) for x in range(n)])


def related_groups(table, pairs, threshold=THRESHOLD, use_leaf=True):
    """Group id per image: images with the same id must stay in one split.

    Links: same reliable leaf_id, identical pixels, or pHash distance <=
    threshold. Images without a reliable leaf_id are never linked through it.
    `table` must be sorted by image_id; the id names the smallest member.
    """
    positions = pd.Series(np.arange(len(table)))
    edges = []
    keys = [table["pixel_sha256"].reset_index(drop=True)]
    if use_leaf:
        reliable = table["leaf_grouped"].astype(bool) & table["leaf_id"].notna()
        keys.append(table["leaf_id"].astype(object).where(reliable).reset_index(drop=True))
    for key in keys:  # groupby drops missing keys, so they stay unlinked
        for members in positions.groupby(key).agg(list):
            edges.extend((members[0], other) for other in members[1:])
    near = pairs[pairs["distance"] <= threshold]
    edges.extend(zip(near["i"], near["j"]))
    labels = connected_components(len(table), edges)
    ids = table["image_id"].to_numpy()
    return pd.Series([f"g_{ids[label]}" for label in labels], index=table.index, name="group_id")


def group_summary(table, group_id):
    """Size, number of classes and largest internal pHash distance of each group.

    A large max_distance means members are connected only through a chain.
    """
    hashes = to_uint64(table["phash"])
    group_id = np.asarray(group_id)
    labels = table["class_label"].to_numpy()
    rows = []
    for name, members in pd.Series(np.arange(len(table))).groupby(group_id):
        members = members.to_numpy()
        widest = 0
        if len(members) > 1:
            values = hashes[members]
            widest = max(int(np.bitwise_count(values[s:s + 512, None] ^ values[None, :]).max())
                         for s in range(0, len(values), 512))
        rows.append({"group_id": name, "size": len(members),
                     "n_classes": len(set(labels[members])), "max_distance": widest})
    return pd.DataFrame(rows).sort_values(["size", "group_id"],
                                          ascending=[False, True]).reset_index(drop=True)


# ---------------------------------------------------------------- artifacts
def analysis_table(manifest, results):
    """Per-image results plus leaf information, sorted by image_id."""
    columns = manifest[["image_id", "leaf_id", "leaf_grouped"]]
    table = results["table"].merge(columns, on="image_id", validate="one_to_one")
    return table.sort_values("image_id").reset_index(drop=True)


def retained_summary(plan):
    """Size of the dataset after removing confirmed duplicates."""
    kept = plan[plan["keep"]]
    counts = kept["class_label"].value_counts()
    return {"retained": int(len(kept)), "excluded": int((~plan["keep"]).sum()),
            "classes": int(len(counts)), "smallest_class": int(counts.min()),
            "meets_requirements": bool(len(kept) >= config.IMAGE_MIN_COUNT and len(counts) >= 5)}


def save_artifacts(out_dir, classes_table, table, pairs, plan, group_id):
    """Write the compact CSV artifacts used by T21. Returns their paths."""
    out_dir = Path(out_dir)
    groups = table[["image_id", "class_label", "leaf_id", "leaf_grouped"]].copy()
    groups["group_id"] = np.asarray(group_id)
    groups["keep"] = groups["image_id"].map(plan.set_index("image_id")["keep"])
    repeated = table[table["pixel_sha256"].duplicated(keep=False)]
    files = {
        "class_summary.csv": classes_table.rename_axis("class_label").reset_index(),
        "exact_duplicates.csv": repeated[["pixel_sha256", "sha256", "image_id", "class_label"]]
        .sort_values(["pixel_sha256", "image_id"]),
        "candidate_pairs.csv": pairs.drop(columns=["i", "j"]),
        "duplicate_plan.csv": plan,
        "related_groups.csv": groups,
    }
    for name, frame in files.items():
        write_text_atomic(out_dir / name, frame.to_csv(index=False, lineterminator="\n"))
    return [out_dir / name for name in files]


# ---------------------------------------------------------------- command line
def main():
    parser = argparse.ArgumentParser(description="Image EDA artifacts (FULL dataset).")
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()
    manifest, report = prepare_images("full")
    check_manifest(manifest)
    results = load_or_analyze(manifest, config.PROJECT_ROOT / report["manifest"],
                              recompute=args.recompute)
    table = analysis_table(manifest, results)
    pairs, _ = candidate_pairs(to_uint64(table["phash"]), max(SENSITIVITY))
    pairs = describe_pairs(pairs, table)
    plan = duplicate_plan(table)
    group_id = related_groups(table, pairs)
    paths = save_artifacts(OUTPUT_DIR, class_summary(manifest), table, pairs, plan, group_id)
    print("Per-image results reused from cache:", results["reused"])
    print("Retained:", retained_summary(plan))
    print("Groups:", group_id.nunique())
    for path in paths:
        print(path.relative_to(config.PROJECT_ROOT).as_posix())


if __name__ == "__main__":
    main()
