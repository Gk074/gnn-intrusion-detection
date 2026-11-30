"""Targeted unit and integration tests for the CICIDS-2018 improvement study."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pytest

from src.baselines.common import (
    compute_alpha_class_weights,
    compute_sample_weights_from_alpha,
)
from src.baselines.eval_utils import save_predictions_npz
from src.eval.threshold_analysis import analyze_model_pair


def _write_synthetic_dataset(root: Path, split_dir: str = "graphs_cicids_episode") -> Path:
    graph_dir = root / split_dir
    graph_dir.mkdir(parents=True, exist_ok=True)
    class_names = ["Benign", "AttackA", "AttackB"]
    (graph_dir / "class_names.json").write_text(json.dumps(class_names), encoding="utf-8")

    rng = np.random.default_rng(7)
    for split, n_edges in (("train", 90), ("val", 30), ("test", 30)):
        edge_index = np.zeros((2, n_edges), dtype=np.int64)
        # Separable signal per class on 39 features
        y = np.array(([0] * (n_edges // 2)) + ([1] * (n_edges // 3)) + ([2] * (n_edges - n_edges // 2 - n_edges // 3)), dtype=np.int64)
        x = rng.normal(0.0, 0.25, size=(n_edges, 39)).astype(np.float32)
        x[y == 1, :5] += 2.0
        x[y == 2, 5:10] += 2.5
        bin_y = (y != 0).astype(np.int64)
        np.savez(
            graph_dir / f"{split}_graph_00000.npz",
            edge_index=edge_index,
            edge_attr=x,
            edge_attack=y,
            edge_label=bin_y,
            num_nodes=5,
        )
    return graph_dir


def test_compute_alpha_class_weights_properties():
    y = np.array([0] * 100 + [1] * 25 + [2] * 4)
    w0 = compute_alpha_class_weights(y, num_classes=3, alpha=0.0)
    assert all(abs(v - 1.0) < 1e-12 for v in w0.values())

    w_half = compute_alpha_class_weights(y, num_classes=3, alpha=0.5)
    w_full = compute_alpha_class_weights(y, num_classes=3, alpha=1.0)
    # Inverse-frequency ordering strictly increases for rarer classes and is tempered by alpha=0.5
    assert w_half[2] > w_half[1] > w_half[0]
    assert w_full[2] > w_half[2]
    assert w_full[0] < w_half[0] < 1.0

    sw = compute_sample_weights_from_alpha(y, num_classes=3, alpha=0.5)
    assert sw.shape == y.shape
    assert np.allclose(sw[y == 2], w_half[2])
    assert np.allclose(sw[y == 0], w_half[0])


def test_threshold_analysis_selects_on_val_and_checks_calibration(tmp_path: Path):
    # Create skewed probability arrays where tau=0.8 improves Precision/F1 without peeking at test.
    val_probs = np.array(
        [
            [0.40, 0.60, 0.00],  # true benign, attack score 0.60 -> FP at 0.50
            [0.35, 0.35, 0.30],  # true benign, attack score 0.65 -> FP at 0.50
            [0.95, 0.03, 0.02],  # true benign
            [0.05, 0.85, 0.10],  # true attack, score 0.95
            [0.10, 0.20, 0.70],  # true attack, score 0.90
        ],
        dtype=np.float64,
    )
    val_true = np.array([0, 0, 0, 1, 2], dtype=np.int64)
    val_pred = np.argmax(val_probs, axis=1)

    test_probs = np.array(
        [
            [0.45, 0.55, 0.00],
            [0.90, 0.05, 0.05],
            [0.05, 0.90, 0.05],
            [0.15, 0.15, 0.70],
        ],
        dtype=np.float64,
    )
    test_true = np.array([0, 0, 1, 2], dtype=np.int64)
    test_pred = np.argmax(test_probs, axis=1)

    val_path = tmp_path / "val_predictions.npz"
    test_path = tmp_path / "test_predictions.npz"
    for split_name, p, yt, yp, pr in (
        ("val", val_path, val_true, val_pred, val_probs),
        ("test", test_path, test_true, test_pred, test_probs),
    ):
        save_predictions_npz(
            p,
            y_true_multiclass=yt,
            y_pred_multiclass=yp,
            y_true_binary=(yt != 0).astype(np.int64),
            y_pred_binary=(yp != 0).astype(np.int64),
            y_proba_multiclass=pr,
            graph_id=np.zeros_like(yt),
            edge_id=np.arange(len(yt), dtype=np.int64),
            class_names=["Benign", "AttackA", "AttackB"],
            benign_class_id=0,
            dataset="cicids_episode",
            split=split_name,
        )

    res, sweep_rows = analyze_model_pair("synthetic", val_path, test_path)
    assert len(sweep_rows) > 0
    assert res["chosen_threshold"] >= 0.65
    assert res["val"]["tuned"]["binary_f1"] == pytest.approx(1.0)
    assert res["val_calibration"]["max_row_sum_error"] < 1e-5
    assert res["test_calibration"]["max_sum_vs_complement_diff"] < 1e-5
    assert res["test"]["tuned"]["binary_f1"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "module,alpha",
    [
        ("src.baselines.train_rf", "0.5"),
        ("src.baselines.train_xgb", "0.5"),
        ("src.baselines.train_mlp", "0.25"),
    ],
)
def test_weight_alpha_cli_end_to_end(tmp_path: Path, module: str, alpha: str):
    data_root = tmp_path / "data"
    out_dir = tmp_path / "out"
    _write_synthetic_dataset(data_root)

    extra = ["--n_estimators", "5", "--workers", "1"]
    if module.endswith("train_mlp"):
        extra = ["--max_epochs", "2", "--patience", "1", "--batch_size", "16", "--workers", "0"]

    cmd = [
        sys.executable,
        "-m",
        module,
        "--dataset",
        "cicids_episode",
        "--data-root",
        str(data_root),
        "--seed",
        "42",
        "--max_samples",
        "80",
        "--weight-alpha",
        alpha,
        "--output-dir",
        str(out_dir),
        *extra,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["validation"]["n_samples"] == 30
    assert (out_dir / "predictions.npz").exists()


def test_real_cicids_episode_integrity_if_present():
    feat_dir = Path("data/features_cicids_episode")
    graph_dir = Path("data/graphs_cicids_episode")
    if not (feat_dir / "scaler.joblib").exists() or not (graph_dir / "class_names.json").exists():
        pytest.skip("Corrected CICIDS episode dataset not mounted locally.")

    class_names = json.loads((graph_dir / "class_names.json").read_text(encoding="utf-8"))
    assert len(class_names) == 15
    assert class_names[0] == "Benign"

    scaler = joblib.load(feat_dir / "scaler.joblib")
    assert len(scaler.mean_) == 39
    assert np.all(np.isfinite(scaler.mean_))
    assert np.all(np.isfinite(scaler.scale_))
    assert np.all(scaler.scale_ > 0)

    train_files = {p.name for p in graph_dir.glob("train_*.npz")}
    val_files = {p.name for p in graph_dir.glob("val_*.npz")}
    test_files = {p.name for p in graph_dir.glob("test_*.npz")}
    assert len(train_files) == 2659
    assert len(val_files) == 342
    assert len(test_files) == 895
    assert train_files.isdisjoint(val_files)
    assert train_files.isdisjoint(test_files)
    assert val_files.isdisjoint(test_files)


def test_fixed_fpr_threshold_selection_respects_budget():
    from scripts.run_operational_fpr_analysis import _eval_at_threshold, _select_tau_for_target_fpr

    rng = np.random.default_rng(123)
    y_bin = np.array([0] * 1000 + [1] * 200, dtype=np.int64)
    scores = np.concatenate([rng.uniform(0.0, 0.7, size=1000), rng.uniform(0.5, 1.0, size=200)])
    for target in (0.001, 0.005, 0.01):
        tau = _select_tau_for_target_fpr(y_bin, scores, target)
        ev = _eval_at_threshold(y_bin, scores, tau)
        assert ev["fpr"] <= target + 1e-12


def test_global_stratified_sampler_distinct_replicates(tmp_path: Path):
    from scripts.run_independent_replicates import _draw_global_stratified_sample, _matrix_sha256

    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    rng = np.random.default_rng(0)
    files = []
    for i in range(4):
        p = graph_dir / f"train_graph_{i:05d}.npz"
        x = rng.normal(size=(50, 39)).astype(np.float32)
        y = np.array([0] * 35 + [1] * 10 + [2] * 5, dtype=np.int64)
        np.savez(p, edge_index=np.zeros((2, 50), dtype=np.int64), edge_attr=x, edge_attack=y, edge_label=(y != 0).astype(np.int64))
        files.append(p)

    counts = {0: 140, 1: 40, 2: 20}
    x42, y42, g42, e42 = _draw_global_stratified_sample(files, counts, 60, 42)
    x43, y43, g43, e43 = _draw_global_stratified_sample(files, counts, 60, 43)
    assert x42.shape == (60, 39)
    assert _matrix_sha256(x42, y42) != _matrix_sha256(x43, y43)
    assert set(zip(g42.tolist(), e42.tolist())) != set(zip(g43.tolist(), e43.tolist()))
