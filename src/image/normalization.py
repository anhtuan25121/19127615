"""Normalization methods, Kolmogorov-Smirnov test and ablation (task T24, B5).

Input of every method: raw RGB uint8 32 x 32 (BOX), flattened (row, column,
channel), so column j belongs to channel j % 3.

    N0  x / 255                                   no fitted statistics (reference)
    N1  (x - min) / (max - min)                   one min and max for all of train
    N2  2 (x - min) / (max - min) - 1
    N3  (x - mean) / std                          one mean and std for all of train
    N4  (x - mean_c) / std_c                      one mean and std per channel c

Statistics are fitted on train only (ddof = 0). No method works per image or
per feature (column). Nothing is clipped.

Zero denominator (constant array or channel): the divisor is replaced by 1, so
the constant maps to 0 before the N2 shift (to -1 for N2).

Classification reuses the T21B split and classifier (src.image.baseline).
"""
import time
import warnings

import numpy as np
from PIL import Image
from scipy.stats import ks_2samp

from src import config
from src.image import baseline as bl
from src.image import resize as rz

# Also the fixed order of simplicity used to break ties.
METHODS = ("N0", "N1", "N2", "N3", "N4")
NAMES = {"N0": "N0 x/255", "N1": "N1 Min-Max [0,1]", "N2": "N2 Min-Max [-1,1]",
         "N3": "N3 Z-score global", "N4": "N4 Z-score per channel"}
CHANNELS = ("R", "G", "B")
SIZE = bl.BASELINE_SIZE
PIXELS_PER_IMAGE = 4      # KS sample, chosen before any result
QUANTILES = (0.01, 0.25, 0.5, 0.75, 0.99)
P_FLOOR = np.finfo(float).tiny  # smallest normal float, about 2.2e-308


# ---------------------------------------------------------------- raw input
def build_raw(paths, root=config.PROJECT_ROOT, size=SIZE):
    """uint8 matrix (n, size*size*3), one image in RAM at a time."""
    paths = list(paths)
    raw = np.empty((len(paths), size * size * 3), dtype=np.uint8)
    for row, path in enumerate(paths):
        with Image.open(root / path) as image:
            raw[row] = bl.rgb_vector(image, size)
    return raw


def channel_counts(raw):
    """Histogram (3, 256) of uint8 values per channel; exact, no sampling."""
    if raw.dtype != np.uint8:
        raise ValueError("expected raw uint8 values")
    return np.stack([np.bincount(raw[..., c::3].ravel(), minlength=256) for c in range(3)])


# ---------------------------------------------------------------- fit and transform
def _moments(counts):
    """(n, mean, population std) of the values 0..255 with these counts, in float64."""
    values = np.arange(256, dtype=np.float64)
    n = counts.sum()
    mean = (counts * values).sum() / n
    return int(n), float(mean), float(np.sqrt((counts * (values - mean) ** 2).sum() / n))


def fit_stats(raw_train):
    """All statistics used by N1-N4, from training pixels only."""
    counts = channel_counts(raw_train)
    pooled = counts.sum(axis=0)
    present = np.flatnonzero(pooled)
    n, mean, std = _moments(pooled)
    per_channel = [_moments(counts[c]) for c in range(3)]
    return {"n_images": len(raw_train), "n_values": n,
            "min": float(present[0]), "max": float(present[-1]), "mean": mean, "std": std,
            "channel_min": [float(np.flatnonzero(counts[c])[0]) for c in range(3)],
            "channel_max": [float(np.flatnonzero(counts[c])[-1]) for c in range(3)],
            "channel_mean": [m for _, m, _ in per_channel],
            "channel_std": [s for _, _, s in per_channel]}


def parameters(method, stats=None):
    """(offset, divisor, gain, shift): y = gain * (x - offset) / divisor + shift.

    offset and divisor have one entry per channel. A zero divisor becomes 1.
    """
    gain, shift = 1.0, 0.0
    if method == "N0":
        offset, divisor = [0.0] * 3, [255.0] * 3
    elif method in ("N1", "N2"):
        offset = [stats["min"]] * 3
        divisor = [stats["max"] - stats["min"]] * 3
        if method == "N2":
            gain, shift = 2.0, -1.0
    elif method == "N3":
        offset, divisor = [stats["mean"]] * 3, [stats["std"]] * 3
    elif method == "N4":
        offset, divisor = list(stats["channel_mean"]), list(stats["channel_std"])
    else:
        raise ValueError(f"unknown method: {method}")
    divisor = np.array(divisor, dtype=np.float64)
    divisor[divisor == 0] = 1.0
    return np.array(offset, dtype=np.float64), divisor, gain, shift


def affine(method, stats=None):
    """(a, b) per channel with y = a * x + b."""
    offset, divisor, gain, shift = parameters(method, stats)
    a = gain / divisor
    return a, shift - a * offset


def transform(values, method, stats=None):
    """float32 copy of values (..., multiple of 3 in the last axis). No clipping."""
    offset, divisor, gain, shift = parameters(method, stats)
    out = np.array(values, dtype=np.float32)  # always a copy
    if not np.isfinite(out).all():
        raise ValueError("non-finite input values")
    pixels = out.reshape(-1, 3)  # view: column c is channel c
    pixels -= offset.astype(np.float32)
    pixels /= divisor.astype(np.float32)
    if gain != 1.0:
        pixels *= np.float32(gain)
    if shift != 0.0:
        pixels += np.float32(shift)
    if not np.isfinite(out).all():
        raise ValueError(f"{method}: non-finite output values")
    return out


def inverse(values, method, stats=None):
    """Back to raw units (float64)."""
    offset, divisor, gain, shift = parameters(method, stats)
    pixels = (np.asarray(values, dtype=np.float64).reshape(-1, 3) - shift) / gain
    return (pixels * divisor + offset).reshape(np.shape(values))


# ---------------------------------------------------------------- distribution summaries
def weighted_quantile(values, counts, q):
    """np.percentile (linear) of the data in which values[i] occurs counts[i] times."""
    order = np.argsort(values, kind="stable")
    values, cumulative = values[order], np.cumsum(counts[order])
    position = np.asarray(q) * (cumulative[-1] - 1)
    low = values[np.searchsorted(cumulative, np.floor(position), side="right")]
    high = values[np.searchsorted(cumulative, np.ceil(position), side="right")]
    return low + (position - np.floor(position)) * (high - low)


def summarize_counts(counts, method=None, stats=None):
    """Exact summaries of all pixels, from the histograms: global and per channel.

    method None: raw values. Returns a list of row dicts.
    """
    values = np.arange(256, dtype=np.float64)
    if method is None:
        mapped = np.stack([values] * 3)
    else:
        a, b = affine(method, stats)
        mapped = a[:, None] * values[None, :] + b[:, None]
    scopes = [("global", mapped.ravel(), counts.ravel())]
    scopes += [(name, mapped[c], counts[c]) for c, name in enumerate(CHANNELS)]
    rows = []
    for scope, data, weight in scopes:
        used = weight > 0
        data, weight = data[used], weight[used]
        mean = (data * weight).sum() / weight.sum()
        row = {"scope": scope, "min": data.min(), "max": data.max(), "mean": mean,
               "std": np.sqrt((weight * (data - mean) ** 2).sum() / weight.sum())}
        row.update({f"q{round(100 * q):02d}": v for q, v in
                    zip(QUANTILES, weighted_quantile(data, weight, QUANTILES))})
        rows.append(row)
    return rows


def array_check(X):
    """Checks computed on the actual transformed array (float64 accumulation)."""
    pixels = np.asarray(X).reshape(-1, 3)
    return {"min": float(pixels.min()), "max": float(pixels.max()),
            "mean": float(pixels.mean(dtype=np.float64)), "std": float(pixels.std(dtype=np.float64)),
            "channel_mean": pixels.mean(axis=0, dtype=np.float64).tolist(),
            "channel_std": pixels.std(axis=0, dtype=np.float64).tolist(),
            "non_finite": int((~np.isfinite(pixels)).sum())}


def outside_range(X, method):
    """Number of values outside the target range of a Min-Max method (else None)."""
    limits = {"N0": (0, 1), "N1": (0, 1), "N2": (-1, 1)}.get(method)
    if limits is None:
        return None
    return int(((X < limits[0] - 1e-6) | (X > limits[1] + 1e-6)).sum())


# ---------------------------------------------------------------- KS test
def sample_positions(n_images, n_pixels=SIZE * SIZE, per_image=PIXELS_PER_IMAGE,
                     seed=config.SEED):
    """(n_images, per_image) pixel positions, drawn without replacement in each image."""
    rng = np.random.default_rng(seed)
    return np.stack([np.sort(rng.choice(n_pixels, per_image, replace=False))
                     for _ in range(n_images)])


def take_pixels(raw, positions):
    """uint8 (n_images * per_image, 3): the sampled RGB pixels, image by image."""
    pixels = raw.reshape(len(raw), -1, 3)
    return pixels[np.arange(len(raw))[:, None], positions].reshape(-1, 3)


def ks(a, b):
    """Two-sided two-sample KS test with the asymptotic p-value. Returns (D, p).

    Here the p-value is descriptive only: pixels are discrete, tied, correlated
    inside images, and the two samples are paired.
    """
    result = ks_2samp(np.ravel(a), np.ravel(b), alternative="two-sided", method="asymp")
    return float(result.statistic), float(result.pvalue)


def format_p(p):
    """p-values below the floating point reporting limit are not printed as zero."""
    return f"< {P_FLOOR:.1e}" if p < P_FLOOR else f"{p:.3g}"


# ---------------------------------------------------------------- classification
def fit_method(method, stats, table, root=config.PROJECT_ROOT):
    """Fit the fixed classifier on train and score validation only.

    stats must come from fit_stats on the train rows. Test rows are not read.
    """
    used = rz.split_order(table[table["split"].isin(["train", "val"])])
    start = time.perf_counter()
    raw = build_raw(used["path"], root=root)
    feature_seconds = time.perf_counter() - start
    start = time.perf_counter()
    X = transform(raw, method, stats)
    transform_seconds = time.perf_counter() - start
    del raw
    labels = used["class_label"].to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bl.evaluate(X, labels, used["split"].to_numpy())
    X_train, y_train = X[:result["n_train"]], labels[:result["n_train"]]
    result["train_accuracy"] = float(np.mean(result["model"].predict(X_train) == y_train))
    result.update(rz.optimality(result["model"], X_train, y_train))
    result.update(method=method, feature_seconds=feature_seconds,
                  transform_seconds=transform_seconds, matrix_mb=X.nbytes / 1e6,
                  n_val=int((used["split"] == "val").sum()),
                  outside_val=outside_range(X[result["n_train"]:], method),
                  warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
                  peak_memory_mb=rz.peak_memory_mb())
    return result


def score_method(model, method, stats, table, name="test", root=config.PROJECT_ROOT):
    """Predictions and metrics of an already fitted model on one split."""
    rows = table[table["split"] == name]
    start = time.perf_counter()
    X = transform(build_raw(rows["path"], root=root), method, stats)
    feature_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predicted = model.predict(X)
    return {"predictions": predicted, "n": len(rows), "feature_seconds": feature_seconds,
            "predict_seconds": time.perf_counter() - start,
            "outside": outside_range(X, method),
            "metrics": bl.compute_metrics(rows["class_label"].to_numpy(), predicted)}


def select_method(results, tolerance=0.005):
    """Validation macro F1 only; within `tolerance` of the best, earlier in METHODS wins."""
    best = max(r["metrics"]["val"]["macro_f1"] for r in results.values())
    return min((name for name, r in results.items()
                if r["metrics"]["val"]["macro_f1"] >= best - tolerance), key=METHODS.index)
