"""Train-only data augmentation, neighbourhood analysis and ablation (task T25, B6).

Order for every augmented image:
    original RGB 256 x 256 -> one augmentation -> BOX to 32 x 32 -> /255 -> flatten.

One augmented image per train image. The family is assigned in a balanced way
inside each class; the random parameters come from a seed derived from the
global seed and the source image id (SHA-256, not Python's hash()). Nothing is
written to disk and the split manifest is never changed.
"""
import hashlib
import time
import warnings

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.neighbors import NearestNeighbors

from src import config
from src.image import baseline as bl
from src.image import normalization as nm
from src.image import resize as rz

FAMILIES = ("hflip", "vflip", "rotate", "crop", "noise", "brightness_contrast")
# Conservative ranges, fixed before any classification result.
ROTATE_DEGREES = (5.0, 15.0)   # magnitude; the sign is random
CROP_FRACTION = (0.85, 0.95)   # of each side, then resized back
NOISE_SIGMA = (3.0, 8.0)       # intensity levels of uint8
FACTOR_OFFSET = (0.05, 0.15)   # brightness and contrast are 1 +- this offset
PAD_SHARE = 0.2                # reflected border added before rotating
PARAM_COLUMNS = ("angle", "crop_side", "crop_left", "crop_top", "sigma", "brightness", "contrast")
ID_PREFIX = "aug_"
SIZE = bl.BASELINE_SIZE
CONFIGS = ("M0", "M1", "Mdup")  # M0 original, M1 original + augmented, Mdup original twice
SELECTABLE = ("M0", "M1")       # Mdup is a control, never a recommendation


# ---------------------------------------------------------------- seeds and parameters
def stable_hash(image_id, purpose, seed=config.SEED):
    """64-bit integer that depends only on (seed, purpose, image_id)."""
    digest = hashlib.sha256(f"{seed}|{purpose}|{image_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def signed(rng, low, high):
    return float(rng.uniform(low, high) * rng.choice((-1.0, 1.0)))


def sample_params(family, seed, size=(256, 256)):
    """Actual parameters of one augmentation, a function of (family, seed, size)."""
    rng = np.random.default_rng([seed, 0])
    width, height = size
    if family in ("hflip", "vflip"):
        return {}
    if family == "rotate":
        return {"angle": signed(rng, *ROTATE_DEGREES)}
    if family == "crop":
        side = int(round(rng.uniform(*CROP_FRACTION) * min(width, height)))
        return {"crop_side": side, "crop_left": int(rng.integers(0, width - side + 1)),
                "crop_top": int(rng.integers(0, height - side + 1))}
    if family == "noise":
        return {"sigma": float(rng.uniform(*NOISE_SIGMA))}
    if family == "brightness_contrast":
        return {"brightness": 1 + signed(rng, *FACTOR_OFFSET),
                "contrast": 1 + signed(rng, *FACTOR_OFFSET)}
    raise ValueError(f"unknown family: {family}")


# ---------------------------------------------------------------- operations (PIL in, PIL out)
def flip_horizontal(image):
    return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)


def flip_vertical(image):
    return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)


def rotate(image, angle):
    """Rotate by angle degrees (counter-clockwise), bilinear, same size.

    The border is first extended by reflection, so no black corners appear;
    the corners contain mirrored content instead.
    """
    array = np.asarray(image)
    pad = int(np.ceil(PAD_SHARE * max(image.size)))
    padded = Image.fromarray(np.pad(array, ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))
    turned = padded.rotate(angle, resample=Image.Resampling.BILINEAR)
    return turned.crop((pad, pad, pad + image.width, pad + image.height))


def crop_resize(image, side, left, top):
    """Square crop of `side` pixels, resized back to the input size (bilinear)."""
    return image.crop((left, top, left + side, top + side)).resize(image.size,
                                                                   Image.Resampling.BILINEAR)


def gaussian_noise(image, sigma, seed):
    """Independent N(0, sigma^2) per pixel and channel, added in float, then clipped."""
    values = np.asarray(image, dtype=np.float64)
    noise = np.random.default_rng([seed, 1]).normal(0.0, sigma, values.shape)
    return Image.fromarray(np.clip(np.rint(values + noise), 0, 255).astype(np.uint8))


def brightness_contrast(image, brightness, contrast):
    """PIL ImageEnhance: brightness first, then contrast (around the mean gray)."""
    return ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(brightness)).enhance(contrast)


def augment(image, family, seed):
    """(new RGB image, parameters). The input image is not modified."""
    image = image.convert("RGB")
    params = sample_params(family, seed, image.size)
    if family == "hflip":
        out = flip_horizontal(image)
    elif family == "vflip":
        out = flip_vertical(image)
    elif family == "rotate":
        out = rotate(image, params["angle"])
    elif family == "crop":
        out = crop_resize(image, params["crop_side"], params["crop_left"], params["crop_top"])
    elif family == "noise":
        out = gaussian_noise(image, params["sigma"], seed)
    else:
        out = brightness_contrast(image, params["brightness"], params["contrast"])
    return out, params


# ---------------------------------------------------------------- plan
def build_plan(table, size=(256, 256), seed=config.SEED):
    """One row of metadata per train image, sorted by source id.

    Families cycle through the images of each class in hash order, and each
    class continues where the previous one stopped, so totals differ by at
    most one. The result depends only on the set of train images.
    """
    train = table[table["split"] == "train"].sort_values("image_id")
    family = {}
    position = 0
    for label in sorted(train["class_label"].unique()):
        ids = train.loc[train["class_label"] == label, "image_id"]
        for image_id in sorted(ids, key=lambda i: stable_hash(i, "assign", seed)):
            family[image_id] = FAMILIES[position % len(FAMILIES)]
            position += 1
    rows = []
    for row in train.itertuples():
        value = stable_hash(row.image_id, "params", seed)
        params = sample_params(family[row.image_id], value, size)
        rows.append({"augmented_id": ID_PREFIX + str(row.image_id), "source_image_id": row.image_id,
                     "group_id": row.group_id, "class_label": row.class_label, "path": row.path,
                     "family": family[row.image_id], "seed": value,
                     **{name: params.get(name, np.nan) for name in PARAM_COLUMNS}})
    plan = pd.DataFrame(rows)
    check_plan(plan, table)
    return plan


def check_plan(plan, table):
    """Raise if the plan could leak or does not cover train exactly once."""
    train = table[table["split"] == "train"].set_index("image_id")
    if sorted(plan["source_image_id"]) != sorted(train.index):
        raise ValueError("the plan must contain every train image exactly once, and no other image")
    if not plan["augmented_id"].is_unique or set(plan["augmented_id"]) & set(table["image_id"]):
        raise ValueError("augmented ids are not unique or collide with original ids")
    source = train.loc[plan["source_image_id"]]
    for column in ("class_label", "group_id"):
        if (source[column].to_numpy() != plan[column].to_numpy()).any():
            raise ValueError(f"{column} differs from the source image")


# ---------------------------------------------------------------- features
def build_pairs(plan, root=config.PROJECT_ROOT, size=SIZE):
    """Original and augmented uint8 matrices in plan order, and timing.

    One source image at a time. rmse_256: RGB root mean square difference at
    256 x 256, before downsampling.
    """
    original = np.empty((len(plan), size * size * 3), dtype=np.uint8)
    augmented = np.empty_like(original)
    rmse_256 = np.empty(len(plan))
    augment_seconds = 0.0
    start = time.perf_counter()
    for row, item in enumerate(plan.itertuples()):
        with Image.open(root / item.path) as handle:
            image = handle.convert("RGB")
        original[row] = bl.rgb_vector(image, size)
        began = time.perf_counter()
        changed, _ = augment(image, item.family, int(item.seed))
        augment_seconds += time.perf_counter() - began
        augmented[row] = bl.rgb_vector(changed, size)
        difference = np.asarray(changed, dtype=np.float32) - np.asarray(image, dtype=np.float32)
        rmse_256[row] = np.sqrt(np.mean(difference ** 2))
    return {"original": original, "augmented": augmented, "rmse_256": rmse_256,
            "augment_seconds": augment_seconds, "seconds": time.perf_counter() - start}


def array_sha256(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def pair_metrics(original, augmented, rmse_256=None):
    """Per image pair on the 32 x 32 features in [0, 1] (one row per pair)."""
    a = nm.transform(original, "N0").reshape(len(original), -1, 3)
    b = nm.transform(augmented, "N0").reshape(len(augmented), -1, 3)
    out = {"mean_original": a.mean(axis=(1, 2)), "mean_augmented": b.mean(axis=(1, 2)),
           "std_original": a.std(axis=(1, 2)), "std_augmented": b.std(axis=(1, 2))}
    for c, name in enumerate(nm.CHANNELS):
        out[f"d_mean_{name}"] = b[..., c].mean(axis=1) - a[..., c].mean(axis=1)
        out[f"d_std_{name}"] = b[..., c].std(axis=1) - a[..., c].std(axis=1)
    difference = (b - a).reshape(len(a), -1)
    out["l2"] = np.linalg.norm(difference, axis=1)
    out["rmse_32_levels"] = 255 * np.sqrt(np.mean(difference ** 2, axis=1))
    if rmse_256 is not None:
        out["rmse_256_levels"] = rmse_256
    return pd.DataFrame(out)


# ---------------------------------------------------------------- t-SNE sample and neighbours
def stratified_sample(labels, n=1000, seed=config.SEED):
    """Sorted row positions, proportional to class size (largest remainder)."""
    labels = np.asarray(labels)
    classes, counts = np.unique(labels, return_counts=True)
    exact = counts * n / counts.sum()
    quota = np.floor(exact).astype(int)
    quota[np.argsort(-(exact - quota), kind="stable")[:n - quota.sum()]] += 1
    rng = np.random.default_rng(seed)
    chosen = [rng.choice(np.flatnonzero(labels == c), q, replace=False)
              for c, q in zip(classes, quota)]
    return np.sort(np.concatenate(chosen))


def neighbour_purity(queries, reference, query_labels, reference_labels, exclude, k=10):
    """Share of the k nearest reference points with the query's class.

    exclude: for each query the reference row that must be ignored (the query
    itself, or the source of an augmented image).
    """
    nearest = NearestNeighbors(n_neighbors=k + 1).fit(reference).kneighbors(queries)[1]
    purity = np.empty(len(queries))
    for row, neighbours in enumerate(nearest):
        kept = neighbours[neighbours != exclude[row]][:k]
        purity[row] = np.mean(reference_labels[kept] == query_labels[row])
    return purity


def other_half_share(embedding, n_pairs, k=10):
    """For each point of [originals, augmented]: share of its k nearest points in
    the embedding that belong to the other half. Itself and its pair are excluded.
    """
    nearest = NearestNeighbors(n_neighbors=k + 2).fit(embedding).kneighbors(embedding)[1]
    index = np.arange(2 * n_pairs)
    share = np.empty(2 * n_pairs)
    for row in index:
        pair = (row + n_pairs) % (2 * n_pairs)
        kept = nearest[row][(nearest[row] != row) & (nearest[row] != pair)][:k]
        share[row] = np.mean((kept >= n_pairs) != (row >= n_pairs))
    return share


# ---------------------------------------------------------------- classification
def fit_config(name, table, plan, root=config.PROJECT_ROOT):
    """Fit the fixed classifier for M0, M1 or Mdup and score validation only.

    Train rows come first: originals, then augmented (M1) or the originals
    again (Mdup). Test rows are not read.
    """
    if name not in CONFIGS:
        raise ValueError(f"unknown configuration: {name}")
    val = table[table["split"] == "val"]
    n = len(plan)
    copies = 1 if name == "M0" else 2
    X = np.empty((copies * n + len(val), SIZE * SIZE * 3), dtype=np.float32)
    start = time.perf_counter()
    augment_seconds, augmented_sha = 0.0, None
    if name == "M1":
        pairs = build_pairs(plan, root=root)
        X[:n], X[n:2 * n] = pairs["original"], pairs["augmented"]
        augment_seconds, augmented_sha = pairs["augment_seconds"], array_sha256(pairs["augmented"])
        del pairs
    else:
        X[:n] = nm.build_raw(plan["path"], root=root)
        if name == "Mdup":
            X[n:2 * n] = X[:n]
    X[copies * n:] = nm.build_raw(val["path"], root=root)
    X /= 255.0  # same arithmetic as bl.build_features
    feature_seconds = time.perf_counter() - start

    labels = np.concatenate([plan["class_label"].to_numpy()] * copies + [val["class_label"].to_numpy()])
    split = np.array(["train"] * (copies * n) + ["val"] * len(val))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bl.evaluate(X, labels, split)
    X_train, y_train = X[:copies * n], labels[:copies * n]
    correct = result["model"].predict(X_train) == y_train
    result["train_accuracy"] = float(correct.mean())
    result["train_accuracy_original"] = float(correct[:n].mean())
    result["train_accuracy_augmented"] = float(correct[n:].mean()) if name == "M1" else np.nan
    result.update(rz.optimality(result["model"], X_train, y_train))
    result.update(config=name, feature_seconds=feature_seconds, augment_seconds=augment_seconds,
                  augmented_sha256=augmented_sha, matrix_mb=X.nbytes / 1e6, n_val=len(val),
                  warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
                  peak_memory_mb=rz.peak_memory_mb())
    return result


def select_config(results, tolerance=0.005):
    """Validation macro F1 of M0 and M1 only; ties go to fewer training samples."""
    names = [name for name in results if name in SELECTABLE]
    best = max(results[name]["metrics"]["val"]["macro_f1"] for name in names)
    tied = [name for name in names if results[name]["metrics"]["val"]["macro_f1"] >= best - tolerance]
    return min(tied, key=lambda name: results[name]["n_train"])
