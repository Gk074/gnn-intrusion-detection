"""Validation-only binary decision-threshold analysis and frozen test evaluation.

Strictly enforces no test-set leakage:
1. Verifies probability normalization, finiteness, and ``Benign`` class index.
2. Computes binary attack probability consistently as ``sum_{c != benign_id} P(c)``.
3. Searches a predefined threshold grid ONLY on the validation partition.
4. Freezes the validation-selected threshold ``tau*`` and evaluates it on held-out test.
5. Keeps original multiclass metrics strictly separate from tuned binary decisions.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_fscore_support

DEFAULT_GRID: List[float] = [round(0.10 + 0.01 * i, 2) for i in range(90)]  # 0.10 .. 0.99


def verify_and_extract_attack_proba(
    y_proba: np.ndarray,
    class_names: Sequence[str],
    benign_id: int,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Verify probability calibration invariants and return binary attack probabilities."""
    if y_proba.ndim != 2 or y_proba.shape[1] != len(class_names):
        raise ValueError(
            f"Probability matrix shape {y_proba.shape} incompatible with {len(class_names)} classes"
        )
    if not (0 <= benign_id < len(class_names)) or str(class_names[benign_id]) != "Benign":
        raise ValueError(
            f"Expected 'Benign' at benign_id={benign_id}, got {class_names[benign_id] if 0 <= benign_id < len(class_names) else 'out-of-range'}"
        )
    if not np.all(np.isfinite(y_proba)):
        raise ValueError("Probability matrix contains non-finite values")
    if np.any(y_proba < -1e-6) or np.any(y_proba > 1.0 + 1e-6):
        raise ValueError("Probability matrix contains values outside [0, 1]")

    row_sums = y_proba.sum(axis=1)
    max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_sum_err > 1e-3:
        raise ValueError(f"Class probabilities do not sum to 1 (max error {max_sum_err:.6f})")

    attack_cols = [i for i in range(len(class_names)) if i != benign_id]
    p_attack_sum = np.clip(y_proba[:, attack_cols].sum(axis=1), 0.0, 1.0)
    p_attack_comp = np.clip(1.0 - y_proba[:, benign_id], 0.0, 1.0)
    max_comp_diff = float(np.max(np.abs(p_attack_sum - p_attack_comp)))

    return p_attack_sum.astype(np.float64), {
        "max_row_sum_error": max_sum_err,
        "max_sum_vs_complement_diff": max_comp_diff,
        "benign_id": int(benign_id),
    }


def compute_binary_decision_metrics(
    y_true_binary: np.ndarray,
    y_pred_binary: np.ndarray,
) -> Dict[str, Any]:
    """Compute binary precision, recall, F1, accuracy, and confusion counts."""
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true_binary, y_pred_binary, labels=[0, 1], average=None, zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary, labels=[0, 1]).ravel()
    total = int(tn + fp + fn + tp)
    return {
        "binary_accuracy": float((tp + tn) / total) if total else 0.0,
        "binary_precision": float(prec[1]),
        "binary_recall": float(rec[1]),
        "binary_f1": float(f1[1]),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def select_threshold_on_validation(
    y_true_binary: np.ndarray,
    p_attack: np.ndarray,
    grid: Iterable[float] = DEFAULT_GRID,
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """Select the binary decision threshold maximizing validation Binary F1."""
    sweep: List[Dict[str, Any]] = []
    best_tau = 0.5
    best_metrics: Dict[str, Any] = {}
    best_key = (-1.0, -1.0, -1.0)  # (f1, precision, -|tau - 0.5|)

    for tau in grid:
        tau_f = float(tau)
        y_pred = (p_attack >= tau_f).astype(np.int64)
        m = compute_binary_decision_metrics(y_true_binary, y_pred)
        m["threshold"] = tau_f
        sweep.append(m)
        key = (m["binary_f1"], m["binary_precision"], -abs(tau_f - 0.5))
        if key > best_key:
            best_key = key
            best_tau = tau_f
            best_metrics = m

    return best_tau, best_metrics, sweep


def analyze_model_pair(
    name: str,
    val_npz_path: Path,
    test_npz_path: Path,
    grid: Sequence[float] = DEFAULT_GRID,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Select threshold on validation predictions and evaluate frozen threshold on test."""
    with np.load(val_npz_path, allow_pickle=True) as val_npz:
        val_cnames = [str(x) for x in val_npz["class_names"]]
        val_benign = int(val_npz["benign_class_id"])
        val_yt_b = val_npz["y_true_binary"].astype(np.int64)
        val_yp_b = val_npz["y_pred_binary"].astype(np.int64)
        val_prob = val_npz["y_proba_multiclass"]

    val_p_att, val_cal = verify_and_extract_attack_proba(val_prob, val_cnames, val_benign)
    val_ap = float(average_precision_score(val_yt_b, val_p_att))
    val_default = compute_binary_decision_metrics(val_yt_b, val_yp_b)
    val_p05 = compute_binary_decision_metrics(val_yt_b, (val_p_att >= 0.5).astype(np.int64))
    best_tau, val_tuned, sweep = select_threshold_on_validation(val_yt_b, val_p_att, grid=grid)

    for row in sweep:
        row["model"] = name

    with np.load(test_npz_path, allow_pickle=True) as test_npz:
        test_cnames = [str(x) for x in test_npz["class_names"]]
        test_benign = int(test_npz["benign_class_id"])
        test_yt_b = test_npz["y_true_binary"].astype(np.int64)
        test_yp_b = test_npz["y_pred_binary"].astype(np.int64)
        test_prob = test_npz["y_proba_multiclass"]

    test_p_att, test_cal = verify_and_extract_attack_proba(test_prob, test_cnames, test_benign)
    test_ap = float(average_precision_score(test_yt_b, test_p_att))
    test_default = compute_binary_decision_metrics(test_yt_b, test_yp_b)
    test_p05 = compute_binary_decision_metrics(test_yt_b, (test_p_att >= 0.5).astype(np.int64))
    test_tuned = compute_binary_decision_metrics(test_yt_b, (test_p_att >= best_tau).astype(np.int64))

    summary = {
        "model": name,
        "chosen_threshold": best_tau,
        "val_calibration": val_cal,
        "test_calibration": test_cal,
        "val": {
            "binary_ap": val_ap,
            "default_argmax": val_default,
            "prob_050": val_p05,
            "tuned": val_tuned,
            "delta_fp": val_tuned["fp"] - val_default["fp"],
            "delta_fn": val_tuned["fn"] - val_default["fn"],
        },
        "test": {
            "binary_ap": test_ap,
            "default_argmax": test_default,
            "prob_050": test_p05,
            "tuned": test_tuned,
            "delta_fp": test_tuned["fp"] - test_default["fp"],
            "delta_fn": test_tuned["fn"] - test_default["fn"],
        },
    }
    return summary, sweep


def main() -> None:
    models = [
        (
            "RF Weighted (balanced_subsample)",
            Path("results/experiments/cicids_episode_100k_seed42/rf/predictions.npz"),
            Path("results/test_evaluation/cicids_episode/rf/predictions.npz"),
        ),
        (
            "RF Unweighted (none)",
            Path("results/experiments/ablation_class_weight_cicids_rf/rf/7201af40/seed_42/predictions.npz"),
            Path("results/test_evaluation/cicids_episode_unweighted/rf/predictions.npz"),
        ),
        (
            "XGBoost Weighted (balanced)",
            Path("results/experiments/cicids_episode_100k_seed42/xgb/predictions.npz"),
            Path("results/test_evaluation/cicids_episode/xgb/predictions.npz"),
        ),
        (
            "XGBoost Unweighted (none)",
            Path("results/experiments/ablation_class_weight_cicids_xgb/xgb/1f927d66/seed_42/predictions.npz"),
            Path("results/test_evaluation/cicids_episode_unweighted/xgb/predictions.npz"),
        ),
        (
            "MLP Weighted (balanced)",
            Path("results/experiments/cicids_episode_100k_seed42/mlp/predictions.npz"),
            Path("results/test_evaluation/cicids_episode/mlp/predictions.npz"),
        ),
        (
            "MLP Unweighted (none)",
            Path("results/experiments/ablation_class_weight_cicids_mlp/mlp/cfc73dfc/seed_42/predictions.npz"),
            Path("results/test_evaluation/cicids_episode_unweighted/mlp/predictions.npz"),
        ),
    ]

    out_dir = Path("results/improvement_study")
    out_dir.mkdir(parents=True, exist_ok=True)

    all_summaries: List[Dict[str, Any]] = []
    all_sweeps: List[Dict[str, Any]] = []
    for label, val_p, test_p in models:
        print(f"[INFO] Analyzing threshold for {label}...")
        summary, sweep = analyze_model_pair(label, val_p, test_p)
        all_summaries.append(summary)
        all_sweeps.extend(sweep)

    (out_dir / "threshold_analysis_summary.json").write_text(
        json.dumps(all_summaries, indent=2), encoding="utf-8"
    )

    csv_path = out_dir / "threshold_analysis_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model",
            "Split",
            "Chosen_Threshold",
            "Default_Prec",
            "Default_Rec",
            "Default_F1",
            "Default_FP",
            "Default_FN",
            "Tuned_Prec",
            "Tuned_Rec",
            "Tuned_F1",
            "Tuned_FP",
            "Tuned_FN",
            "Delta_FP",
            "Delta_FN",
            "Binary_AP",
        ])
        for s in all_summaries:
            for split in ("val", "test"):
                d = s[split]["default_argmax"]
                t = s[split]["tuned"]
                writer.writerow([
                    s["model"],
                    split,
                    f"{s['chosen_threshold']:.2f}",
                    f"{d['binary_precision']:.6f}",
                    f"{d['binary_recall']:.6f}",
                    f"{d['binary_f1']:.6f}",
                    d["fp"],
                    d["fn"],
                    f"{t['binary_precision']:.6f}",
                    f"{t['binary_recall']:.6f}",
                    f"{t['binary_f1']:.6f}",
                    t["fp"],
                    t["fn"],
                    s[split]["delta_fp"],
                    s[split]["delta_fn"],
                    f"{s[split]['binary_ap']:.6f}",
                ])

    sweep_path = out_dir / "threshold_sweep_validation.csv"
    with sweep_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["model", "threshold", "binary_accuracy", "binary_precision", "binary_recall", "binary_f1", "tn", "fp", "fn", "tp"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_sweeps:
            writer.writerow({k: row[k] for k in fieldnames})

    print(f"[INFO] Threshold analysis saved to {out_dir}")


if __name__ == "__main__":
    main()
