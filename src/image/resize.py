"""Resizing experiments: SSIM, PSNR and resolution ablation (task T22, B3).

Quality protocol: original 256 x 256 RGB -> BOX down to s x s -> BICUBIC back
to 256 x 256 -> compare with the same original. The numbers describe this whole
pipeline, not the small image alone.

Classification reuses the T21B split, features and classifier (src.image.baseline).
"""
import multiprocessing
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import softmax
from skimage.metrics import structural_similarity

from src import config
from src.image import baseline as bl
from src.image import split as sp

RESOLUTIONS = (32, 64, 128)
DOWNSAMPLE = bl.BASELINE_RESAMPLE      # BOX, as in the T21B baseline
UPSAMPLE = Image.Resampling.BICUBIC    # used only to measure SSIM and PSNR
DATA_RANGE = 255                       # uint8 images
MAX_WORKERS = 8                        # each worker needs its own libraries in RAM


# ---------------------------------------------------------------- resizing
def downsample(image, size):
    """PIL image -> RGB PIL image of size x size (the original is not changed)."""
    return image.convert("RGB").resize((size, size), DOWNSAMPLE)


def reconstruct(image, size):
    """Down to size x size, then back to the input dimensions; uint8 (H, W, 3)."""
    image = image.convert("RGB")
    return np.asarray(downsample(image, size).resize(image.size, UPSAMPLE))


# ---------------------------------------------------------------- quality
def ssim_rgb(original, other):
    """Mean SSIM over the three channels (7 x 7 uniform window, K1=0.01, K2=0.03)."""
    return float(structural_similarity(original, other, channel_axis=-1, data_range=DATA_RANGE))


def mse_rgb(original, other):
    """Mean squared error over all pixels and channels, in float64 (no uint8 wrap)."""
    if original.shape != other.shape:
        raise ValueError(f"shapes differ: {original.shape} and {other.shape}")
    difference = original.astype(np.float64) - other.astype(np.float64)
    return float(np.mean(difference ** 2))


def psnr_rgb(original, other):
    """10 log10(255^2 / MSE) in dB; +inf when the images are identical."""
    mse = mse_rgb(original, other)
    return float("inf") if mse == 0 else float(10 * np.log10(DATA_RANGE ** 2 / mse))


def image_quality(path, size, root=config.PROJECT_ROOT):
    with Image.open(root / path) as image:
        original = np.asarray(image.convert("RGB"))
        rebuilt = reconstruct(image, size)
    return ssim_rgb(original, rebuilt), mse_rgb(original, rebuilt), psnr_rgb(original, rebuilt)


def evaluate_quality(paths, size, root=config.PROJECT_ROOT, workers=None):
    """DataFrame (ssim, mse, psnr), one row per path, in the given order.

    Images are read one at a time inside each worker process.
    """
    paths = list(paths)
    workers = min(os.cpu_count(), MAX_WORKERS) if workers is None else workers
    one = partial(image_quality, size=size, root=root)
    if workers <= 1:
        rows = [one(path) for path in paths]
    else:
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
            rows = list(pool.map(one, paths, chunksize=64))
    return pd.DataFrame(rows, columns=["ssim", "mse", "psnr"])


def quality_summary(values):
    """Statistics of one metric; infinite values are counted, not replaced."""
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    p5, p25, p75, p95 = np.percentile(finite, [5, 25, 75, 95])
    return {"images": len(values), "infinite": int(np.isinf(values).sum()),
            "mean": finite.mean(), "median": np.median(finite), "std": finite.std(ddof=1),
            "p5": p5, "p25": p25, "p75": p75, "p95": p95,
            "min": finite.min(), "max": finite.max()}


# ---------------------------------------------------------------- classification
def split_order(table):
    """Rows grouped as train, val, test; image order inside each split is kept.

    Contiguous splits let evaluate() use array views instead of copies. The
    training matrix is the same, row for row, as in the T21B baseline.
    """
    rank = table["split"].map({name: k for k, name in enumerate(sp.SPLITS)})
    return table.iloc[np.argsort(rank.to_numpy(), kind="stable")].reset_index(drop=True)


def peak_memory_mb():
    """Peak resident memory of this process."""
    if sys.platform == "win32":
        import psutil  # installed with ipykernel
        return psutil.Process().memory_info().peak_wset / 1e6
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e6  # Linux: KiB


def optimality(model, X, y, chunk=500):
    """Check of convergence, recomputed in float64 from the fitted coefficients.

    For 3 or more classes (scikit-learn uses a different form for 2).

    Objective of scikit-learn (multinomial): mean log loss + ||W||^2 / (2 C n).
    Returns the largest absolute gradient entry (compare with tol), the mean log
    loss and the norm of W.
    """
    if len(model.classes_) < 3:
        raise ValueError("needs 3 or more classes")
    W, b = model.coef_.astype(np.float64), model.intercept_.astype(np.float64)
    onehot = np.asarray(y)[:, None] == model.classes_[None, :]
    grad_W, grad_b, loss, n = np.zeros_like(W), np.zeros_like(b), 0.0, len(X)
    for start in range(0, n, chunk):
        rows = slice(start, start + chunk)
        A = X[rows].astype(np.float64)
        probability = softmax(A @ W.T + b, axis=1)
        loss -= np.log(probability[onehot[rows]]).sum()
        difference = probability - onehot[rows]
        grad_W += difference.T @ A
        grad_b += difference.sum(axis=0)
    grad_W = grad_W / n + W / (model.C * n)
    return {"max_gradient": float(max(np.abs(grad_W).max(), np.abs(grad_b / n).max())),
            "train_log_loss": float(loss / n), "weight_norm": float(np.linalg.norm(W))}


def fit_resolution(size, table, root=config.PROJECT_ROOT):
    """Fit the fixed classifier on train and score validation only.

    table: split manifest (path, class_label, split). Test rows are not read.
    """
    used = split_order(table[table["split"].isin(["train", "val"])])
    start = time.perf_counter()
    X = bl.build_features(used["path"], size=size, root=root)
    feature_seconds = time.perf_counter() - start
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bl.evaluate(X, used["class_label"].to_numpy(), used["split"].to_numpy())
    X_train = X[:result["n_train"]]
    y_train = used["class_label"].to_numpy()[:result["n_train"]]
    result["train_accuracy"] = float(np.mean(result["model"].predict(X_train) == y_train))
    result.update(optimality(result["model"], X_train, y_train))
    result.update(size=size, feature_seconds=feature_seconds, matrix_mb=X.nbytes / 1e6,
                  n_val=int((used["split"] == "val").sum()),
                  warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
                  peak_memory_mb=peak_memory_mb())
    return result


def score_split(model, size, table, name="test", root=config.PROJECT_ROOT):
    """Predictions and metrics of an already fitted model on one split."""
    rows = table[table["split"] == name]
    start = time.perf_counter()
    X = bl.build_features(rows["path"], size=size, root=root)
    feature_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predicted = model.predict(X)
    return {"predictions": predicted, "n": len(rows), "feature_seconds": feature_seconds,
            "predict_seconds": time.perf_counter() - start,
            "metrics": bl.compute_metrics(rows["class_label"].to_numpy(), predicted)}


def in_new_process(function, *args):
    """Run in a fresh process: memory is released and its peak is measured alone."""
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        return pool.submit(function, *args).result()
