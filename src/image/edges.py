"""Edge detection, edge density, one-way ANOVA and ablation (task T27, B8).

Order for every image:
    original RGB 256 x 256 -> rgb2gray on [0, 1] -> six binary edge maps
    -> edge density (share of edge pixels)
    -> number of edge pixels in each 8 x 8 block (32 x 32 occupancy features).

Gradient conventions of scikit-image 0.26:
    sobel, prewitt: kernels normalised to a unit sum of the smoothing weights,
        magnitude sqrt((Gx^2 + Gy^2) / 2), reflected border.
    canny: Gaussian smoothing, then the unnormalised scipy.ndimage Sobel
        (4 times larger), non-maximum suppression, hysteresis; the 1 pixel
        image border is never an edge.

Classification reuses the T21B split and classifier (src.image.baseline).
"""
import multiprocessing
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from skimage.color import rgb2gray
from skimage.feature import canny
from skimage.filters import prewitt, sobel
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from src import config
from src.image import augmentation as ag
from src.image import baseline as bl
from src.image import resize as rz

# Fixed before any class comparison or classification result.
GRADIENTS = {"sobel": sobel, "prewitt": prewitt}
QUANTILE_CONFIGS = {"S1": ("sobel", 0.85), "S2": ("sobel", 0.95),
                    "P1": ("prewitt", 0.85), "P2": ("prewitt", 0.95)}
CANNY_CONFIGS = {"C1": {"sigma": 1.0, "low_threshold": 0.1, "high_threshold": 0.2},
                 "C2": {"sigma": 2.0, "low_threshold": 0.1, "high_threshold": 0.2}}
DETECTORS = ("S1", "S2", "P1", "P2", "C1", "C2")   # order of the stored maps
SIMPLICITY = ("P1", "P2", "S1", "S2", "C1", "C2")  # tie break: Prewitt, Sobel, Canny
EXPERIMENT = {"E1": "S1", "E2": "S2", "E3": "P1", "E4": "P2", "E5": "C1", "E6": "C2"}
SIDE = bl.BASELINE_SIZE                            # 32
IMAGE_SIDE = 256
BLOCK = IMAGE_SIDE // SIDE                         # 8
THRESHOLD_PIXELS = 64                              # sampled pixels per train image
DARK_CORNER = 0.05                                 # criterion of B7
TIE_TOLERANCE = 0.005
MAX_WORKERS = 8


# ---------------------------------------------------------------- one image
def grayscale(rgb):
    """uint8 RGB (H, W, 3) -> float64 in [0, 1]: Y = 0.2125 R + 0.7154 G + 0.0721 B."""
    return rgb2gray(np.asarray(rgb, dtype=np.float64) / 255.0)


def load_gray(path, root=config.PROJECT_ROOT):
    with Image.open(root / path) as image:
        return grayscale(np.asarray(image.convert("RGB")))


def edge_maps(gray, thresholds):
    """dict detector -> bool map. Each gradient is computed once and thresholded twice.

    thresholds: absolute gradient thresholds of S1, S2, P1, P2 (strict >).
    """
    gradients = {name: function(gray) for name, function in GRADIENTS.items()}
    maps = {name: gradients[detector] > thresholds[name]
            for name, (detector, _) in QUANTILE_CONFIGS.items()}
    maps.update({name: canny(gray, **params) for name, params in CANNY_CONFIGS.items()})
    return maps


def block_counts(edge_map, block=BLOCK):
    """Number of edge pixels in each block x block square, as uint8, row major.

    counts / block^2 is the mean of the block (the BOX reduction), so the mean
    of the reduced values is exactly the edge density of the full map.
    """
    height, width = edge_map.shape
    if height % block or width % block or block * block > 255:
        raise ValueError("map size must be a multiple of the block, block at most 15")
    blocks = edge_map.astype(np.uint16).reshape(height // block, block, width // block, block)
    return blocks.sum(axis=(1, 3)).astype(np.uint8).ravel()


def image_counts(path, thresholds, root=config.PROJECT_ROOT):
    """uint8 (6, 1024): block counts of the six maps, in DETECTORS order."""
    gray = load_gray(path, root)
    if gray.shape != (IMAGE_SIDE, IMAGE_SIDE):
        raise ValueError(f"{path}: unexpected size {gray.shape}")
    maps = edge_maps(gray, thresholds)
    return np.stack([block_counts(maps[name]) for name in DETECTORS])


def sample_gradients(item, per_image=THRESHOLD_PIXELS, root=config.PROJECT_ROOT):
    """(2, per_image): sobel and prewitt magnitudes at pixels fixed by the image id."""
    image_id, path = item
    gray = load_gray(path, root)
    rng = np.random.default_rng(ag.stable_hash(image_id, "edge-threshold"))
    positions = rng.choice(gray.size, per_image, replace=False)
    return np.stack([function(gray).ravel()[positions] for function in GRADIENTS.values()])


# ---------------------------------------------------------------- all images
def parallel_map(function, items, workers=None):
    """[function(item)] in the given order, with a bounded pool of spawned processes."""
    items = list(items)
    workers = min(os.cpu_count(), MAX_WORKERS) if workers is None else workers
    if workers <= 1:
        return [function(item) for item in items]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(function, items, chunksize=64))


def fit_thresholds(table, root=config.PROJECT_ROOT, workers=None, per_image=THRESHOLD_PIXELS):
    """Absolute thresholds of S1, S2, P1, P2 from sampled pixels of TRAIN images only."""
    train = table[table["split"] == "train"]
    values = parallel_map(partial(sample_gradients, per_image=per_image, root=root),
                          zip(train["image_id"], train["path"]), workers)
    pooled = np.concatenate(values, axis=1)
    order = list(GRADIENTS)
    return {name: float(np.quantile(pooled[order.index(detector)], level))
            for name, (detector, level) in QUANTILE_CONFIGS.items()}


def extract(paths, thresholds, root=config.PROJECT_ROOT, workers=None):
    """uint8 (n_images, 6, 1024) block counts, one image in memory per worker."""
    paths = list(paths)
    out = np.empty((len(paths), len(DETECTORS), SIDE * SIDE), dtype=np.uint8)
    for row, counts in enumerate(parallel_map(
            partial(image_counts, thresholds=thresholds, root=root), paths, workers)):
        out[row] = counts
    return out


def densities(counts):
    """(n_images, 6) edge density of the full 256 x 256 maps."""
    return counts.sum(axis=2, dtype=np.int64) / (IMAGE_SIDE * IMAGE_SIDE)


def occupancy(counts):
    """float32 share of edge pixels per block, in [0, 1] (not binarised)."""
    return counts.astype(np.float32) / (BLOCK * BLOCK)


# ---------------------------------------------------------------- statistics
def split_groups(values, labels):
    values, labels = np.asarray(values, dtype=np.float64), np.asarray(labels)
    if not np.isfinite(values).all():
        raise ValueError("non-finite values")
    groups = [values[labels == c] for c in np.unique(labels)]
    if len(groups) < 2 or min(len(g) for g in groups) < 2:
        raise ValueError("needs at least two groups with at least two values each")
    return groups


def anova(values, labels):
    """Classical one-way ANOVA with sums of squares and effect sizes.

    omega squared is reported as computed (it may be slightly negative).
    """
    groups = split_groups(values, labels)
    everything = np.concatenate(groups)
    n, k = len(everything), len(groups)
    grand = everything.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_within = sum(((g - g.mean()) ** 2).sum() for g in groups)
    if ss_within <= 1e-24 * max(1.0, (everything ** 2).sum()):
        raise ValueError("zero within-group variance: F is not defined")
    df_between, df_within = k - 1, n - k
    ms_between, ms_within = ss_between / df_between, ss_within / df_within
    result = stats.f_oneway(*groups)
    ss_total = ss_between + ss_within
    return {"groups": k, "n": n, "F": float(result.statistic), "p": float(result.pvalue),
            "df_between": df_between, "df_within": df_within,
            "ss_between": float(ss_between), "ss_within": float(ss_within),
            "ms_between": float(ms_between), "ms_within": float(ms_within),
            "eta_squared": float(ss_between / ss_total),
            "omega_squared": float((ss_between - df_between * ms_within) / (ss_total + ms_within))}


def welch(values, labels):
    """Welch one-way ANOVA (unequal variances), statsmodels."""
    result = anova_oneway(split_groups(values, labels), use_var="unequal", welch_correction=True)
    df_between, df_within = result.df
    return {"F": float(result.statistic), "p": float(result.pvalue),
            "df_between": float(df_between), "df_within": float(df_within)}


def kruskal(values, labels):
    result = stats.kruskal(*split_groups(values, labels))
    return {"H": float(result.statistic), "p": float(result.pvalue)}


def brown_forsythe(values, labels):
    """Levene test with median centring, and the ratio of the largest to smallest variance."""
    groups = split_groups(values, labels)
    result = stats.levene(*groups, center="median")
    variances = np.array([g.var(ddof=1) for g in groups])
    return {"statistic": float(result.statistic), "p": float(result.pvalue),
            "variance_ratio": float(variances.max() / variances.min())}


def residuals(values, labels):
    """value - mean of its class."""
    series = pd.Series(np.asarray(values, dtype=np.float64))
    return (series - series.groupby(np.asarray(labels)).transform("mean")).to_numpy()


def holm(p_values):
    """Holm adjusted p-values, in the given order."""
    return multipletests(np.asarray(p_values, dtype=float), method="holm")[1]


def icc(values, groups):
    """One-way ICC(1) among groups with at least two members: share of the
    variance that lies between related-image groups.
    """
    frame = pd.DataFrame({"v": np.asarray(values, dtype=float), "g": np.asarray(groups)})
    size = frame.groupby("g")["v"].transform("size")
    frame = frame[size >= 2]
    sizes = frame.groupby("g").size()
    n, k = len(frame), len(sizes)
    means = frame.groupby("g")["v"].transform("mean")
    ms_between = ((means - frame["v"].mean()) ** 2).sum() / (k - 1)
    ms_within = ((frame["v"] - means) ** 2).sum() / (n - k)
    k0 = (n - (sizes ** 2).sum() / n) / (k - 1)
    return float((ms_between - ms_within) / (ms_between + (k0 - 1) * ms_within))


def representatives(table):
    """Boolean mask: one image per (group_id, class_label), chosen by a hash of its id.

    Neither edge densities nor classifier results are used. A group that
    contains two labels gives one image for each of them.
    """
    key = table["image_id"].map(lambda i: ag.stable_hash(i, "representative"))
    chosen = key.groupby([table["group_id"], table["class_label"]]).idxmin()
    return table.index.isin(chosen)


def pairwise_welch(values, labels):
    """All class pairs: mean difference, Cohen's d (pooled sd) and Holm adjusted Welch p."""
    values, labels = np.asarray(values, dtype=np.float64), np.asarray(labels)
    classes = np.unique(labels)
    rows = []
    for i, a in enumerate(classes):
        for b in classes[i + 1:]:
            x, y = values[labels == a], values[labels == b]
            pooled = np.sqrt(((len(x) - 1) * x.var(ddof=1) + (len(y) - 1) * y.var(ddof=1))
                             / (len(x) + len(y) - 2))
            rows.append({"class_a": a, "class_b": b, "difference": x.mean() - y.mean(),
                         "cohen_d": (x.mean() - y.mean()) / pooled,
                         "p": stats.ttest_ind(x, y, equal_var=False).pvalue})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"])
    return out


def dark_background(X):
    """B7 criterion on 32 x 32 RGB features in [0, 1]: median of the four corner
    pixels (mean of the three channels) below 0.05.
    """
    corners = X.reshape(-1, SIDE, SIDE, 3)[:, [0, 0, -1, -1], [0, -1, 0, -1]].mean(axis=2)
    return np.median(corners, axis=1) < DARK_CORNER


# ---------------------------------------------------------------- classification
def features_for(rows, counts=None, use_rgb=False, root=config.PROJECT_ROOT):
    """float32 features of `rows`: RGB (3072), edge occupancy (1024) or both (RGB first).

    counts: (len(rows), 1024) block counts of ONE detector, aligned with rows.
    """
    if counts is None and not use_rgb:
        raise ValueError("no features requested")
    if counts is not None and counts.shape != (len(rows), SIDE * SIDE):
        raise ValueError("counts are not aligned with the rows")
    if counts is None:
        return bl.build_features(rows["path"], root=root)
    if not use_rgb:
        return occupancy(counts)
    n_rgb = SIDE * SIDE * 3
    X = np.empty((len(rows), n_rgb + SIDE * SIDE), dtype=np.float32)
    X[:, :n_rgb] = bl.build_features(rows["path"], root=root)
    X[:, n_rgb:] = occupancy(counts)
    return X


def fit_config(name, used, counts=None, use_rgb=False, root=config.PROJECT_ROOT):
    """Fit the fixed classifier on train and score validation only.

    used: train rows followed by validation rows; counts aligned with them.
    """
    if set(used["split"]) != {"train", "val"}:
        raise ValueError("fit_config takes train and validation rows only")
    start = time.perf_counter()
    X = features_for(used, counts, use_rgb, root)
    feature_seconds = time.perf_counter() - start
    labels = used["class_label"].to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bl.evaluate(X, labels, used["split"].to_numpy())
    X_train, y_train = X[:result["n_train"]], labels[:result["n_train"]]
    result["train_accuracy"] = float(np.mean(result["model"].predict(X_train) == y_train))
    result.update(rz.optimality(result["model"], X_train, y_train))
    result.update(config=name, feature_seconds=feature_seconds, matrix_mb=X.nbytes / 1e6,
                  n_val=int((used["split"] == "val").sum()),
                  warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
                  peak_memory_mb=rz.peak_memory_mb())
    return result


def score_config(model, rows, counts=None, use_rgb=False, root=config.PROJECT_ROOT):
    """Predictions and metrics of a fitted model on the given rows."""
    X = features_for(rows, counts, use_rgb, root)
    start = time.perf_counter()
    predicted = model.predict(X)
    return {"predictions": predicted, "n": len(rows),
            "predict_seconds": time.perf_counter() - start,
            "metrics": bl.compute_metrics(rows["class_label"].to_numpy(), predicted)}


def select_edge(results, tolerance=TIE_TOLERANCE):
    """Edge-only experiment (E1-E6) by validation macro F1; ties follow SIMPLICITY."""
    names = [name for name in results if name in EXPERIMENT]
    best = max(results[name]["metrics"]["val"]["macro_f1"] for name in names)
    tied = [name for name in names
            if results[name]["metrics"]["val"]["macro_f1"] >= best - tolerance]
    return min(tied, key=lambda name: SIMPLICITY.index(EXPERIMENT[name]))


def select_final(results, tolerance=TIE_TOLERANCE):
    """All experiments: validation macro F1; ties: fewer features, then SIMPLICITY."""
    best = max(r["metrics"]["val"]["macro_f1"] for r in results.values())
    tied = [name for name, r in results.items()
            if r["metrics"]["val"]["macro_f1"] >= best - tolerance]
    return min(tied, key=lambda name: (results[name]["n_features"],
                                       SIMPLICITY.index(EXPERIMENT[name]) if name in EXPERIMENT else -1))
