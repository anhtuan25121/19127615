"""Tests of src.image.pca on small synthetic data (no dataset, no large fits)."""
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.linear_model import LogisticRegression

from src.image import augmentation as ag
from src.image import baseline as bl
from src.image import pca as pc
from src.image import split as sp


def toy_data(n=200, d=12, seed=0):
    """Correlated features with clearly different variances; split labels."""
    rng = np.random.default_rng(seed)
    mixing = np.linalg.qr(rng.normal(size=(d, d)))[0]
    X = (rng.normal(size=(n, d)) * np.linspace(3, 0.1, d)) @ mixing.T + 1.0
    split = np.array(["train"] * (n // 2) + ["val"] * (n // 4) + ["test"] * (n - n // 2 - n // 4))
    return X.astype(np.float32), split


def toy_table(folder, n=60):
    """Random images of two colour levels, listed like the split manifest."""
    rng = np.random.default_rng(1)
    rows = []
    for i in range(n):
        label = bl.LABELS[i % 3]
        pixels = rng.integers(0, 120, (40, 40, 3)) + 60 * (i % 3)
        Image.fromarray(pixels.astype(np.uint8)).save(folder / f"{i}.png")
        rows.append({"image_id": f"i{i:03d}", "path": f"{i}.png", "class_label": label,
                     "split": ("train", "train", "val", "test")[i % 4]})
    return pd.DataFrame(rows)


def test_pca_uses_train_rows_only_and_centers_on_them():
    X, split = toy_data()
    before = X.copy()
    first = pc.fit_full_pca(X, split)
    changed = X.copy()
    changed[split != "train"] = 99.0
    second = pc.fit_full_pca(changed, split)
    np.testing.assert_allclose(first.mean_, X[split == "train"].astype(np.float64).mean(axis=0))
    np.testing.assert_array_equal(first.mean_, second.mean_)
    np.testing.assert_array_equal(first.explained_variance_, second.explained_variance_)
    assert first.n_samples_ == (split == "train").sum()
    assert first.components_.dtype == np.float64 and not first.whiten
    np.testing.assert_array_equal(X, before)


def test_full_spectrum_is_valid_and_matches_independent_computation():
    X, split = toy_data()
    pca = pc.fit_full_pca(X, split)
    check = pc.check_spectrum(pca)
    assert check["n_components"] == X.shape[1]
    assert check["finite"] and check["sorted_descending"] and check["min_eigenvalue"] >= 0
    assert check["ratio_sum"] == pytest.approx(1.0)
    assert check["orthogonality_error"] < 1e-10
    assert (np.diff(np.cumsum(pca.explained_variance_ratio_)) >= 0).all()
    raw = pc.covariance_spectrum(X[split == "train"], pca.mean_, batch=7)
    np.testing.assert_allclose(raw, pca.explained_variance_, rtol=1e-8)
    reference = np.linalg.eigvalsh(np.cov(X[split == "train"].astype(np.float64), rowvar=False))
    np.testing.assert_allclose(raw, reference[::-1], rtol=1e-8)


def test_threshold_component_count_and_boundaries():
    cumulative = [0.5, 0.9, 0.95, 0.99, 1.0]
    assert pc.components_for(cumulative, 0.90) == 2     # equality counts
    assert pc.components_for(cumulative, 0.900001) == 3
    assert pc.components_for(cumulative, 0.99) == 4
    assert pc.components_for(cumulative, 0.1) == 1
    with pytest.raises(ValueError):
        pc.components_for([0.5, 0.8], 0.9)


def test_projection_matches_sklearn_and_reconstruction_improves():
    X, split = toy_data()
    pca = pc.fit_full_pca(X, split)
    scores = pc.project(X, pca.mean_, pca.components_[:5], batch=33)
    assert scores.shape == (len(X), 5) and scores.dtype == np.float32
    np.testing.assert_allclose(scores, pca.transform(X.astype(np.float64))[:, :5], atol=1e-5)
    errors = pc.reconstruction_errors(X, pca.mean_, pca.components_, range(1, X.shape[1] + 1))
    assert (np.diff(errors["mse_mean"]) <= 1e-12).all()
    assert errors["mse_mean"].iloc[-1] < 1e-20
    np.testing.assert_allclose(pc.reconstruct(X, pca.mean_, pca.components_), X, atol=1e-10)


def test_train_reconstruction_error_equals_discarded_eigenvalues():
    X, split = toy_data()
    pca = pc.fit_full_pca(X, split)
    train = X[split == "train"]
    errors = pc.reconstruction_errors(train, pca.mean_, pca.components_, [3])
    n = len(train)
    expected = pca.explained_variance_[3:].sum() * (n - 1) / n / X.shape[1]
    assert errors.loc[3, "mse_mean"] == pytest.approx(expected, rel=1e-9)


def test_full_rotation_keeps_predictions_of_regularized_logistic_regression():
    """Equivalence holds for exact optima. Two numerical limits matter:
    floating point precision (float32 input stays float32 inside scikit-learn)
    and the stopping criteria of lbfgs (at the default tol = 1e-4 the two bases
    stop at slightly different points). Hence float64 and tol = 1e-9 here.
    """
    X, split = toy_data()
    X = X.astype(np.float64)
    y = np.where(X[:, 0] + X[:, 1] > 2, "a", np.where(X[:, 2] > 1, "b", "c"))
    pca = pc.fit_full_pca(X, split)
    scores = (X - pca.mean_) @ pca.components_.T
    train = split == "train"
    settings = {"tol": 1e-9, "max_iter": 5000}
    original = LogisticRegression(**settings).fit(X[train], y[train])
    rotated = LogisticRegression(**settings).fit(scores[train], y[train])
    np.testing.assert_allclose(original.predict_proba(X), rotated.predict_proba(scores), atol=1e-4)
    assert np.linalg.norm(original.coef_) == pytest.approx(np.linalg.norm(rotated.coef_), rel=1e-4)


def test_stratified_sample_is_deterministic_and_has_every_class():
    labels = np.repeat(np.array(list("abcdefghij")), [150, 70, 130, 60, 120, 110, 90, 370, 26, 110])
    first = ag.stratified_sample(labels, 200)
    np.testing.assert_array_equal(first, ag.stratified_sample(labels, 200))
    assert len(first) == 200 and len(np.unique(first)) == 200
    assert set(labels[first]) == set(labels)


def test_tsne_settings_and_information():
    X, _ = toy_data()
    embedding, info = pc.tsne_embed(X[:80], max_iter=250)
    assert embedding.shape == (80, 2) and info["n_points"] == 80 and info["input_dim"] == 12
    assert pc.TSNE_PARAMS["perplexity"] == 30 and pc.TSNE_PARAMS["random_state"] == 42


def test_purity_excludes_the_point_itself():
    points = np.array([[0.0], [1.0], [10.0], [12.0]])
    labels = np.array(["a", "b", "b", "b"])
    np.testing.assert_array_equal(pc.purity(points, labels, k=1), [0, 0, 1, 1])
    assert pc.chance_purity(labels) == pytest.approx(3 * 2 / (4 * 3))


def test_fit_config_never_reads_test_and_keeps_originals(tmp_path):
    table = toy_table(tmp_path)
    used, X = pc.load_features(table, root=tmp_path)
    assert used["split"].tolist() == sorted(used["split"], key=sp.SPLITS.index)
    pca = pc.fit_full_pca(X, used["split"])
    before = {p: p.read_bytes() for p in tmp_path.glob("*.png")}
    for row in table.itertuples():
        if row.split == "test":
            (tmp_path / row.path).rename(tmp_path / f"hidden_{row.path}")
    result = pc.fit_config("P5", table, pca.mean_, pca.components_[:5], root=tmp_path)
    assert result["n_features"] == 5 and list(result["metrics"]) == ["val"]
    assert result["n_train"] == (table["split"] == "train").sum()
    for row in table.itertuples():
        if row.split == "test":
            (tmp_path / f"hidden_{row.path}").rename(tmp_path / row.path)
    scored = pc.score_config(result["model"], table, pca.mean_, pca.components_[:5],
                             root=tmp_path)
    assert scored["n"] == (table["split"] == "test").sum()
    assert {p: p.read_bytes() for p in tmp_path.glob("*.png")} == before


def test_p0_is_the_baseline_pipeline(tmp_path):
    table = toy_table(tmp_path)
    used, X = pc.load_features(table, root=tmp_path)
    direct = bl.evaluate(X, used["class_label"].to_numpy(), used["split"].to_numpy())
    result = pc.fit_config("P0", table, root=tmp_path)
    assert result["n_features"] == 3072
    assert result["metrics"]["val"] == direct["metrics"]["val"]


def test_selection_uses_validation_only_and_prefers_fewer_features():
    def result(f1, features, test_f1):
        return {"metrics": {"val": {"macro_f1": f1}, "test": {"macro_f1": test_f1}},
                "n_features": features}

    results = {"P0": result(0.670, 3072, 0.1), "P50": result(0.600, 50, 0.9),
               "P90": result(0.667, 200, 0.2)}
    assert pc.select_config(results) == "P90"
    results["P90"] = result(0.664, 200, 0.9)
    assert pc.select_config(results) == "P0"


def test_frozen_split_checksum_is_enforced(tmp_path):
    (tmp_path / "split_manifest.csv").write_text("image_id\nx\n", encoding="utf-8")
    with pytest.raises(ValueError):
        sp.load_split(out_dir=tmp_path)
    assert sp.FROZEN_SHA256 == "e13890887b36b55c7bfa9470a34d2a7247d71f6d27b438664456a4a7c85361b3"
