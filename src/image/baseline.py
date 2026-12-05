"""Baselines and the fixed ablation protocol for image experiments (task T21, B2).

Protocol for T22-T27:
  1. Same frozen split (src.image.split.load_split) and the same images.
  2. Same classifier: make_classifier(), parameters in CLASSIFIER_PARAMS.
  3. Change only the preprocessing step under study.
  4. Anything learned from data is fitted on train only (`learn`).
  5. Augmented samples are added to train only (`extra_train`).
  6. Choose configurations on validation (select_by_validation); ask for test
     metrics only after the choice is fixed, and never change the split.
"""
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)

from src import config

LABELS = list(config.IMAGE_CLASSES)  # fixed order of every table and matrix
BASELINE_SIZE = 32
BASELINE_RESAMPLE = Image.Resampling.BOX  # 256 -> 32: mean of each 8 x 8 block
CLASSIFIER_PARAMS = {
    "C": 1.0,              # inverse L2 strength: scikit-learn default, not tuned
    "solver": "lbfgs",     # multinomial loss, deterministic
    "tol": 1e-4,
    "max_iter": 5000,      # high enough to converge
    "class_weight": None,  # no re-weighting in the controlled baseline
    "fit_intercept": True,
    "random_state": config.SEED,  # not used by lbfgs, set for the record
}
METRIC_NAMES = ("accuracy", "macro_f1", "balanced_accuracy")
# Largest absolute difference accepted when the baseline is refitted on another
# machine. An empirical engineering tolerance, set above the largest difference
# observed between Windows and the Linux CI runner (0.0030). It is not a
# statistical equivalence threshold.
REPRODUCTION_TOLERANCE = 0.005


# ---------------------------------------------------------------- features
def rgb_vector(image, size=BASELINE_SIZE, resample=BASELINE_RESAMPLE):
    """Resize to size x size RGB and flatten (row, column, channel), uint8."""
    small = image.convert("RGB").resize((size, size), resample)
    return np.asarray(small, dtype=np.uint8).reshape(-1)


def build_features(paths, size=BASELINE_SIZE, root=config.PROJECT_ROOT):
    """float32 matrix (n_images, size*size*3) in [0, 1], one image in RAM at a time."""
    paths = list(paths)
    X = np.empty((len(paths), size * size * 3), dtype=np.float32)
    for row, path in enumerate(paths):
        with Image.open(root / path) as image:
            X[row] = rgb_vector(image, size)
    X /= 255.0  # fixed constant, nothing is learned from data
    return X


# ---------------------------------------------------------------- models and metrics
def make_classifier():
    return LogisticRegression(**CLASSIFIER_PARAMS)


def make_majority():
    return DummyClassifier(strategy="most_frequent")


def compute_metrics(y_true, y_pred, labels=LABELS):
    """Accuracy, macro F1 and balanced accuracy.

    A class that is never predicted has undefined precision; it counts as 0.
    Balanced accuracy = mean recall over the classes present in y_true.
    """
    f1 = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)[2]
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1.mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred))}


def per_class(y_true, y_pred, labels=LABELS):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0)
    predicted = pd.Series(y_pred).value_counts().reindex(labels, fill_value=0).to_numpy()
    return pd.DataFrame({"precision": precision, "recall": recall, "f1": f1,
                         "support": support, "predicted": predicted}, index=labels)


def confusion(y_true, y_pred, labels=LABELS, normalize=False):
    """Rows = true class, columns = predicted class. normalize: each row sums to 1."""
    return confusion_matrix(y_true, y_pred, labels=labels, normalize="true" if normalize else None)


def check_reproduction(measured, reference, tolerance=REPRODUCTION_TOLERANCE):
    """Differences measured - reference, both ordered as METRIC_NAMES.

    A refit of the same pipeline on another machine need not give identical
    predictions: lbfgs stops at `tol`, and its path depends on floating-point
    rounding. Raises ValueError if a difference exceeds the tolerance or is NaN.
    """
    measured = np.asarray(measured, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if measured.shape != (len(METRIC_NAMES),) or reference.shape != measured.shape:
        raise ValueError(f"expected the {len(METRIC_NAMES)} values of {METRIC_NAMES}")
    differences = {name: float(value) for name, value in zip(METRIC_NAMES, measured - reference)}
    if not all(abs(value) <= tolerance for value in differences.values()):
        raise ValueError(f"baseline not reproduced within {tolerance}: measured - reference = {differences}")
    return differences


def take_rows(array, mask):
    """array[mask]; a read-only view (no copy) when the rows are one contiguous block."""
    index = np.flatnonzero(mask)
    if len(index) and index[-1] - index[0] + 1 == len(index):
        view = array[index[0]:index[-1] + 1]
        view.flags.writeable = False  # a transform must not change X in place
        return view
    return array[mask]


def evaluate(X, y, split, model=None, learn=None, extra_train=None, eval_splits=("val",)):
    """Fit on train and score the requested splits.

    X: features of all images; y: labels; split: "train"/"val"/"test" per row.
    learn: function(X_train) returning a transform that is applied to every split.
    extra_train: (features, labels) added to training only (augmentation).
    Test metrics are returned only when "test" is listed in eval_splits.
    """
    y, split = np.asarray(y), np.asarray(split)
    model = make_classifier() if model is None else model
    train = split == "train"
    X_train, y_train = take_rows(X, train), y[train]
    transform = learn(X_train) if learn else (lambda values: values)
    X_train = transform(X_train)
    if extra_train is not None:
        X_train = np.vstack([X_train, transform(extra_train[0])])
        y_train = np.concatenate([y_train, extra_train[1]])
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    n_iter = getattr(model, "n_iter_", None)
    result = {"model": model, "fit_seconds": fit_seconds, "n_features": int(X_train.shape[1]),
              "n_train": len(y_train), "train_matrix_mb": X_train.nbytes / 1e6,
              "n_iter": None if n_iter is None else int(np.max(n_iter)),
              "metrics": {}, "predictions": {}, "predict_seconds": {}}
    if result["n_iter"] is not None:
        result["converged"] = result["n_iter"] < model.max_iter
    for name in eval_splits:
        rows = split == name
        start = time.perf_counter()
        predicted = model.predict(transform(take_rows(X, rows)))
        result["predict_seconds"][name] = time.perf_counter() - start
        result["predictions"][name] = predicted
        result["metrics"][name] = compute_metrics(y[rows], predicted)
    return result


def comparison_table(results):
    """One row per (experiment, split) from {name: evaluate() output}."""
    rows = [{"experiment": name, "split": part, "n_features": r["n_features"], **scores,
             "fit_seconds": r["fit_seconds"], "train_matrix_mb": r["train_matrix_mb"]}
            for name, r in results.items() for part, scores in r["metrics"].items()]
    return pd.DataFrame(rows).set_index(["experiment", "split"])


def select_by_validation(results, tolerance=0.0):
    """Frozen rule: highest validation macro F1; ties go to fewer features.

    Configurations within `tolerance` of the best macro F1 count as tied.
    """
    best = max(r["metrics"]["val"]["macro_f1"] for r in results.values())
    tied = [name for name, r in results.items()
            if r["metrics"]["val"]["macro_f1"] >= best - tolerance]
    return min(tied, key=lambda name: (results[name]["n_features"],
                                       -results[name]["metrics"]["val"]["macro_f1"], name))
