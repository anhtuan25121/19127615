"""Full PCA spectrum, reconstruction, visualization measures and ablation (task T26, B7).

Features: original RGB 256 x 256 -> BOX to 32 x 32 -> /255 -> flatten (3072).
PCA is fitted once, on the train rows only, with every component kept:
    PCA(n_components=None, svd_solver="covariance_eigh", whiten=False), float64.
No augmentation, no extra standardization. Classification reuses the T21B split
and classifier (src.image.baseline).
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src import config
from src.image import augmentation as ag
from src.image import baseline as bl
from src.image import resize as rz

PCA_PARAMS = {"n_components": None, "svd_solver": "covariance_eigh", "whiten": False}
THRESHOLDS = (0.90, 0.95, 0.99)
FIXED_K = (2, 10, 50)   # reconstruction levels added to k90, k95, k99
TSNE_INPUT = 50         # first components of the full train PCA
TSNE_PARAMS = {"n_components": 2, "perplexity": 30.0, "init": "pca", "learning_rate": "auto",
               "max_iter": 1000, "method": "barnes_hut", "random_state": config.SEED}
SAMPLE_SIZE = 2000      # train images drawn only for the t-SNE comparison
NEIGHBOURS = 10
TIE_TOLERANCE = 0.005   # validation macro F1


# ---------------------------------------------------------------- features and PCA
def load_features(table, root=config.PROJECT_ROOT):
    """(rows ordered train, val, test; float32 matrix of all of them in [0, 1])."""
    used = rz.split_order(table)
    return used, bl.build_features(used["path"], root=root)


def fit_full_pca(X, split):
    """PCA with every component, fitted on the train rows in float64. X is not modified."""
    X_train = np.asarray(X)[np.asarray(split) == "train"].astype(np.float64)  # a copy
    return PCA(**PCA_PARAMS).fit(X_train)


def covariance_spectrum(X_train, mean, batch=2000):
    """Eigenvalues of the train covariance, descending and NOT clipped.

    scikit-learn sets negative eigenvalues of covariance_eigh to zero; this
    independent computation (centering first) shows what was there.
    """
    n, d = X_train.shape
    covariance = np.zeros((d, d))
    for start in range(0, n, batch):
        centered = X_train[start:start + batch].astype(np.float64) - mean
        covariance += centered.T @ centered
    covariance /= n - 1
    return np.linalg.eigvalsh(covariance)[::-1]


def check_spectrum(pca):
    """Validity measures of a fitted full PCA."""
    eigenvalues, ratios = pca.explained_variance_, pca.explained_variance_ratio_
    gram = pca.components_ @ pca.components_.T
    return {"n_components": int(pca.n_components_),
            "finite": bool(np.isfinite(eigenvalues).all() and np.isfinite(ratios).all()),
            "min_eigenvalue": float(eigenvalues.min()),
            "sorted_descending": bool((np.diff(eigenvalues) <= 1e-12).all()),
            "ratio_sum": float(ratios.sum()),
            "orthogonality_error": float(np.abs(gram - np.eye(len(gram))).max())}


def components_for(cumulative, threshold):
    """Smallest k whose cumulative explained variance ratio is >= threshold."""
    cumulative = np.asarray(cumulative, dtype=np.float64)
    reached = np.flatnonzero(cumulative >= threshold)
    if len(reached) == 0:
        raise ValueError(f"the spectrum never reaches {threshold}")
    return int(reached[0]) + 1


# ---------------------------------------------------------------- projection and reconstruction
def project(X, mean, components, batch=2000):
    """Scores (X - mean) V^T in float64 arithmetic, returned as float32, batch by batch."""
    out = np.empty((len(X), len(components)), dtype=np.float32)
    for start in range(0, len(X), batch):
        out[start:start + batch] = (X[start:start + batch].astype(np.float64) - mean) @ components.T
    return out


def reconstruct(X, mean, components):
    """mean + (X - mean) V^T V, not clipped."""
    scores = (np.asarray(X, dtype=np.float64) - mean) @ components.T
    return mean + scores @ components


def reconstruction_errors(X, mean, components, ks, batch=1000):
    """One row per k, over all rows of X (features in [0, 1]); values are not clipped.

    MSE is per feature. RMSE is also given in uint8 intensity levels and PSNR
    uses a data range of 1. outside_0_1 is the share of reconstructed values
    that would be clipped for display.
    """
    rows = []
    for k in ks:
        mse, outside = np.empty(len(X)), 0
        for start in range(0, len(X), batch):
            original = X[start:start + batch].astype(np.float64)
            rebuilt = reconstruct(original, mean, components[:k])
            mse[start:start + batch] = np.mean((rebuilt - original) ** 2, axis=1)
            outside += int(((rebuilt < 0) | (rebuilt > 1)).sum())
        rows.append({"k": int(k), "mse_mean": mse.mean(),
                     "rmse_levels_mean_mse": 255 * np.sqrt(mse.mean()),
                     "rmse_levels_median_image": 255 * np.median(np.sqrt(mse)),
                     "psnr_db_median": float(np.median(-10 * np.log10(mse))),
                     "outside_0_1": outside / X.size})
    return pd.DataFrame(rows).set_index("k")


# ---------------------------------------------------------------- visualization measures
def tsne_embed(scores, **changes):
    """2D t-SNE of the given PCA scores. Returns (embedding, information)."""
    model = TSNE(**{**TSNE_PARAMS, **changes})
    start = time.perf_counter()
    embedding = model.fit_transform(scores)
    return embedding, {"n_points": len(scores), "input_dim": int(scores.shape[1]),
                       "kl_divergence": float(model.kl_divergence_), "n_iter": int(model.n_iter_),
                       "seconds": time.perf_counter() - start}


def purity(space, labels, k=NEIGHBOURS):
    """Per point: share of its k nearest other points that have its class."""
    return ag.neighbour_purity(space, space, labels, labels, np.arange(len(space)), k)


def chance_purity(labels):
    """Expected purity when neighbours ignore the class: sum of p_c * share of the others."""
    _, counts = np.unique(labels, return_counts=True)
    n = counts.sum()
    return float((counts * (counts - 1)).sum() / (n * (n - 1)))


# ---------------------------------------------------------------- classification
def features_for(rows, mean=None, components=None, root=config.PROJECT_ROOT):
    """(features, build seconds, projection seconds). mean None: the 3072 pixels."""
    start = time.perf_counter()
    X = bl.build_features(rows["path"], root=root)
    built = time.perf_counter()
    if mean is not None:
        X = project(X, mean, components)
    return X, built - start, time.perf_counter() - built


def fit_config(name, table, mean=None, components=None, root=config.PROJECT_ROOT):
    """Fit the fixed classifier on train and score validation only.

    mean, components: from the single train PCA, cut to the first k rows of V.
    Test rows are not read.
    """
    used = rz.split_order(table[table["split"].isin(["train", "val"])])
    X, feature_seconds, projection_seconds = features_for(used, mean, components, root)
    labels = used["class_label"].to_numpy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = bl.evaluate(X, labels, used["split"].to_numpy())
    X_train, y_train = X[:result["n_train"]], labels[:result["n_train"]]
    result["train_accuracy"] = float(np.mean(result["model"].predict(X_train) == y_train))
    result.update(rz.optimality(result["model"], X_train, y_train))
    result.update(config=name, feature_seconds=feature_seconds,
                  projection_seconds=projection_seconds, matrix_mb=X.nbytes / 1e6,
                  n_val=int((used["split"] == "val").sum()),
                  warnings=[f"{w.category.__name__}: {w.message}" for w in caught],
                  peak_memory_mb=rz.peak_memory_mb())
    return result


def score_config(model, table, mean=None, components=None, name="test", root=config.PROJECT_ROOT):
    """Predictions and metrics of an already fitted model on one split."""
    rows = table[table["split"] == name]
    X, _, _ = features_for(rows, mean, components, root)
    start = time.perf_counter()
    predicted = model.predict(X)
    return {"predictions": predicted, "n": len(rows),
            "predict_seconds": time.perf_counter() - start,
            "metrics": bl.compute_metrics(rows["class_label"].to_numpy(), predicted)}


def select_config(results, tolerance=TIE_TOLERANCE):
    """Validation macro F1; within `tolerance` of the best, fewer features win."""
    return bl.select_by_validation(results, tolerance)
