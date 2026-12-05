"""Color space representations, PCA explained variance and ablation (task T23, B4).

Operation order for every representation:
    original RGB 256 x 256 -> BOX to 32 x 32 (uint8) -> divide by 255
    -> color conversion -> fixed channel scaling -> flatten (row, column, channel).

Scaling constants are fixed in advance and learned from no data:
    RGB   R, G, B      /255                      -> [0, 1]
    GRAY  Y            rgb2gray                  -> [0, 1]
    HSV   H, S, V      rgb2hsv (H = turn / 360)  -> [0, 1]
    LAB   L*, a*, b*   L*/100, (a*+128)/255, (b*+128)/255
The LAB convention is the usual 8-bit encoding. It is not a universal bound of
a* and b*; observed ranges are measured and nothing is clipped.

Classification reuses the T21B split and classifier (src.image.baseline).
"""
import time
import warnings

import numpy as np
from PIL import Image
from skimage.color import rgb2gray, rgb2hsv, rgb2lab
from sklearn.decomposition import PCA

from src import config
from src.image import baseline as bl
from src.image import resize as rz

# Also the fixed order of simplicity used to break ties (fewest conversion steps first).
SPACES = ("RGB", "GRAY", "HSV", "LAB")
CHANNELS = {"RGB": ("R", "G", "B"), "GRAY": ("Y",), "HSV": ("H", "S", "V"),
            "LAB": ("L*", "a*", "b*")}
SIZE = bl.BASELINE_SIZE
LAB_OFFSET = np.array([0, 128, 128], dtype=np.float32)
LAB_RANGE = np.array([100, 255, 255], dtype=np.float32)
RANGE_TOLERANCE = 1e-6  # float rounding allowed around [0, 1]
LOW_SATURATION = 0.1    # hue is unstable below this value (descriptive only)
HUE_WRAP = 0.05         # hue this close to 0 or 1 is the same red region

PCA_PARAMS = {
    "n_components": 50,
    "svd_solver": "randomized",
    "iterated_power": 7,
    "n_oversamples": 10,
    "random_state": config.SEED,
}


# ---------------------------------------------------------------- conversion
def convert(rgb, space):
    """uint8 RGB (..., 3) -> float32 (..., channels) in native units."""
    unit = np.asarray(rgb).astype(np.float32) / 255.0
    if space == "RGB":
        return unit
    if space == "GRAY":
        return rgb2gray(unit)[..., None]  # Y = 0.2125 R + 0.7154 G + 0.0721 B
    if space == "HSV":
        return rgb2hsv(unit)
    if space == "LAB":
        return rgb2lab(unit)              # sRGB input, D65 white, 2 degree observer
    raise ValueError(f"unknown color space: {space}")


def scale(values, space):
    """Fixed, data-independent scaling of native values. Never clips."""
    if space == "LAB":
        return (values + LAB_OFFSET) / LAB_RANGE
    return values


def n_features(space, size=SIZE):
    return size * size * len(CHANNELS[space])


def build_features(paths, space, root=config.PROJECT_ROOT, size=SIZE, chunk=1000):
    """(X, ranges): float32 matrix (n, size*size*channels) and observed ranges.

    Images are read one at a time and converted `chunk` images at a time.
    ranges: native min and max per channel, number of scaled values outside
    [0, 1] and, for HSV, shares of low-saturation and near-wrap-around pixels.
    """
    paths = list(paths)
    channels = len(CHANNELS[space])
    X = np.empty((len(paths), n_features(space, size)), dtype=np.float32)
    low = np.full(channels, np.inf)
    high = np.full(channels, -np.inf)
    outside = low_saturation = near_wrap = 0
    buffer = np.empty((min(chunk, len(paths)), size, size, 3), dtype=np.uint8)
    for start in range(0, len(paths), chunk):
        batch = paths[start:start + chunk]
        for row, path in enumerate(batch):
            with Image.open(root / path) as image:
                buffer[row] = bl.rgb_vector(image, size).reshape(size, size, 3)
        native = convert(buffer[:len(batch)], space)
        low = np.minimum(low, native.min(axis=(0, 1, 2)))
        high = np.maximum(high, native.max(axis=(0, 1, 2)))
        scaled = scale(native, space)
        outside += int(((scaled < -RANGE_TOLERANCE) | (scaled > 1 + RANGE_TOLERANCE)).sum())
        if space == "HSV":
            hue, saturation = native[..., 0], native[..., 1]
            low_saturation += int((saturation < LOW_SATURATION).sum())
            near_wrap += int(((hue < HUE_WRAP) | (hue > 1 - HUE_WRAP)).sum())
        X[start:start + len(batch)] = scaled.reshape(len(batch), -1)
    if not np.isfinite(X).all():
        raise ValueError(f"{space}: non-finite feature values")
    ranges = {"min": low.tolist(), "max": high.tolist(), "outside_0_1": outside}
    if space == "HSV":
        pixels = len(paths) * size * size
        ranges.update(low_saturation_share=low_saturation / pixels,
                      near_wrap_share=near_wrap / pixels)
    return X, ranges


# ---------------------------------------------------------------- PCA
def fit_pca(X_train, **changes):
    """PCA with PCA_PARAMS. X_train is not modified (sklearn centers a copy)."""
    return PCA(**{**PCA_PARAMS, **changes}).fit(X_train)


def variance_summary(ratios):
    """Cumulative ratios after checking that the ratios are valid."""
    ratios = np.asarray(ratios, dtype=float)
    cumulative = np.cumsum(ratios)
    if (not np.isfinite(ratios).all() or (ratios < 0).any() or (np.diff(ratios) > 1e-6).any()
            or cumulative[-1] > 1 + 1e-6):
        raise ValueError("invalid explained variance ratios")
    return cumulative


def channel_variance(X, space):
    """Share of the total feature variance carried by each channel."""
    channels = len(CHANNELS[space])
    variance = X.var(axis=0, dtype=np.float64).reshape(-1, channels).sum(axis=0)
    return variance / variance.sum()


def space_pca(space, table, root=config.PROJECT_ROOT, check_exact=True):
    """PCA of one representation, fitted on the train rows of the split only.

    check_exact: also solve with the exact covariance eigendecomposition, as a
    reference for the randomized approximation.
    """
    paths = table.loc[table["split"] == "train", "path"]
    start = time.perf_counter()
    X, ranges = build_features(paths, space, root=root)
    feature_seconds = time.perf_counter() - start
    start = time.perf_counter()
    pca = fit_pca(X)
    pca_seconds = time.perf_counter() - start
    result = {"space": space, "n_features": X.shape[1], "n_train": len(X),
              "n_components": int(pca.n_components_),
              "ratios": pca.explained_variance_ratio_.astype(float),
              "cumulative": variance_summary(pca.explained_variance_ratio_),
              "total_variance": float(X.var(axis=0, ddof=1, dtype=np.float64).sum()),
              "channel_variance": channel_variance(X, space), "ranges": ranges,
              "feature_seconds": feature_seconds, "pca_seconds": pca_seconds,
              "matrix_mb": X.nbytes / 1e6, "peak_memory_mb": rz.peak_memory_mb()}
    if check_exact:
        exact = fit_pca(X, svd_solver="covariance_eigh").explained_variance_ratio_
        result["exact_cumulative"] = variance_summary(exact)
    return result


# ---------------------------------------------------------------- classification
def fit_space(space, table, root=config.PROJECT_ROOT):
    """Fit the fixed classifier on train and score validation only.

    table: split manifest (path, class_label, split). Test rows are not read.
    """
    used = rz.split_order(table[table["split"].isin(["train", "val"])])
    start = time.perf_counter()
    X, ranges = build_features(used["path"], space, root=root)
    feature_seconds = time.perf_counter() - start
    labels = used["class_label"].to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bl.evaluate(X, labels, used["split"].to_numpy())
    X_train, y_train = X[:result["n_train"]], labels[:result["n_train"]]
    result["train_accuracy"] = float(np.mean(result["model"].predict(X_train) == y_train))
    result.update(rz.optimality(result["model"], X_train, y_train))
    result.update(space=space, feature_seconds=feature_seconds, matrix_mb=X.nbytes / 1e6,
                  n_val=int((used["split"] == "val").sum()), ranges=ranges,
                  warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
                  peak_memory_mb=rz.peak_memory_mb())
    return result


def score_space(model, space, table, name="test", root=config.PROJECT_ROOT):
    """Predictions and metrics of an already fitted model on one split."""
    rows = table[table["split"] == name]
    start = time.perf_counter()
    X, ranges = build_features(rows["path"], space, root=root)
    feature_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predicted = model.predict(X)
    return {"predictions": predicted, "n": len(rows), "feature_seconds": feature_seconds,
            "predict_seconds": time.perf_counter() - start, "ranges": ranges,
            "metrics": bl.compute_metrics(rows["class_label"].to_numpy(), predicted)}


def select_space(results, tolerance=0.005):
    """Rule fixed before any test score, from validation results only.

    1. Spaces within `tolerance` of the best validation macro F1 are tied.
    2. Among tied spaces: fewer features.
    3. Same number of features: earlier in SPACES (fewer conversion steps).
    """
    best = max(r["metrics"]["val"]["macro_f1"] for r in results.values())
    tied = [name for name, r in results.items()
            if r["metrics"]["val"]["macro_f1"] >= best - tolerance]
    return min(tied, key=lambda name: (results[name]["n_features"], SPACES.index(name)))
