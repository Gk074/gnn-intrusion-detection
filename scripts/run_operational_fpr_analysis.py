"""Priority 3 & Priority 5: Operational fixed-FPR evaluation and minority-class error analysis."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve

from src.eval.threshold_analysis import verify_and_extract_attack_proba


ROOT = Path(__file__).resolve().parents[1]


def _eval_at_threshold(y_true_bin: np.ndarray, scores: np.ndarray, tau: float) -> Dict[str, Any]:
    pred = (scores >= tau).astype(np.int64)
    tn = int(((y_true_bin == 0) & (pred == 0)).sum())
    fp = int(((y_true_bin == 0) & (pred == 1)).sum())
    fn = int(((y_true_bin == 1) & (pred == 0)).sum())
    tp = int(((y_true_bin == 1) & (pred == 1)).sum())
    n = tn + fp + fn + tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    alert_rate = (tp + fp) / n if n > 0 else 0.0
    return {
        "threshold": float(tau),
        "fpr": float(fpr),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "alert_rate": float(alert_rate),
    }


def _select_tau_for_target_fpr(y_true_bin: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Choose smallest score threshold on validation guaranteeing validation FPR <= target_fpr."""
    neg_scores = np.sort(scores[y_true_bin == 0])[::-1]
    n_neg = int(neg_scores.shape[0])
    max_fp = int(np.floor(target_fpr * n_neg))
    if max_fp <= 0:
        return float(neg_scores[0] + 1e-7)
    if max_fp >= n_neg:
        return 0.0
    # Cutoff strictly above the (max_fp)-th largest benign score when ties exist
    boundary = float(neg_scores[max_fp - 1])
    next_below = float(neg_scores[max_fp])
    if boundary > next_below:
        return float(0.5 * (boundary + next_below))
    # Ties at exact boundary: step slightly above boundary to ensure fp <= max_fp
    strictly_above = neg_scores[neg_scores > boundary]
    if strictly_above.size == 0:
        return float(boundary + 1e-7)
    return float(strictly_above[-1])


def run_fpr_analysis() -> None:
    out_dir = ROOT / "results" / "improvement_study" / "operational_fpr"
    out_dir.mkdir(parents=True, exist_ok=True)

    models: List[Tuple[str, Path, Path]] = [
        (
            "RF Improved (alpha=0.5, 500K)",
            ROOT / "results" / "improvement_study" / "budget_scaling" / "rf_500k_alpha_0.5_seed_42" / "predictions.npz",
            ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "rf" / "predictions.npz",
        ),
        (
            "XGB Improved (alpha=0.5, 300K)",
            ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_300k_alpha_0.5_seed_42" / "predictions.npz",
            ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "xgb" / "predictions.npz",
        ),
        (
            "XGB Improved (alpha=0.5, 500K)",
            ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_500k_alpha_0.5_seed_42" / "predictions.npz",
            ROOT / "results" / "improvement_study" / "xgb_500k_eval" / "test_eval" / "predictions.npz",
        ),
        (
            "MLP Improved (alpha=0.25, 300K)",
            ROOT / "results" / "improvement_study" / "budget_scaling" / "mlp_300k_alpha_0.25_seed_42" / "predictions.npz",
            ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "mlp" / "predictions.npz",
        ),
        (
            "RF Weighted Baseline (alpha=1.0, 100K)",
            ROOT / "results" / "experiments" / "cicids_episode_100k_seed42" / "rf" / "predictions.npz",
            ROOT / "results" / "test_evaluation" / "cicids_episode" / "rf" / "predictions.npz",
        ),
        (
            "XGB Weighted Baseline (alpha=1.0, 100K)",
            ROOT / "results" / "experiments" / "cicids_episode_100k_seed42" / "xgb" / "predictions.npz",
            ROOT / "results" / "test_evaluation" / "cicids_episode" / "xgb" / "predictions.npz",
        ),
        (
            "MLP Weighted Baseline (alpha=1.0, 100K)",
            ROOT / "results" / "experiments" / "cicids_episode_100k_seed42" / "mlp" / "predictions.npz",
            ROOT / "results" / "test_evaluation" / "cicids_episode" / "mlp" / "predictions.npz",
        ),
    ]

    fpr_targets = [0.001, 0.005, 0.01]
    rows: List[Dict[str, Any]] = []
    pr_downsampled: Dict[str, Dict[str, List[float]]] = {}

    for label, val_npz_p, test_npz_p in models:
        vz = np.load(val_npz_p, allow_pickle=False)
        tz = np.load(test_npz_p, allow_pickle=False)

        v_cnames = [str(x) for x in vz["class_names"]]
        v_benign = int(vz["benign_class_id"]) if "benign_class_id" in vz else v_cnames.index("Benign")
        vy = vz["y_true_binary"].astype(np.int64)
        vs, _ = verify_and_extract_attack_proba(vz["y_proba_multiclass"], v_cnames, v_benign)

        t_cnames = [str(x) for x in tz["class_names"]]
        t_benign = int(tz["benign_class_id"]) if "benign_class_id" in tz else t_cnames.index("Benign")
        ty = tz["y_true_binary"].astype(np.int64)
        ty_pred_argmax = (tz["y_pred_multiclass"].astype(np.int64) != t_benign).astype(np.int64)
        ts, _ = verify_and_extract_attack_proba(tz["y_proba_multiclass"], t_cnames, t_benign)
        test_ap = float(average_precision_score(ty, ts))

        # Downsampled PR curve points (200 quantiles) for compact plotting
        prec_c, rec_c, _ = precision_recall_curve(ty, ts)
        idx = np.linspace(0, len(prec_c) - 1, min(200, len(prec_c)), dtype=int)
        pr_downsampled[label] = {
            "precision": [float(prec_c[i]) for i in idx],
            "recall": [float(rec_c[i]) for i in idx],
            "ap": test_ap,
        }

        # Argmax decision rule row for clear separation vs probability threshold rules
        tn_a = int(((ty == 0) & (ty_pred_argmax == 0)).sum())
        fp_a = int(((ty == 0) & (ty_pred_argmax == 1)).sum())
        fn_a = int(((ty == 1) & (ty_pred_argmax == 0)).sum())
        tp_a = int(((ty == 1) & (ty_pred_argmax == 1)).sum())
        rows.append(
            {
                "model": label,
                "operating_point": "multiclass_argmax",
                "target_val_fpr": None,
                "frozen_threshold": "argmax != 0",
                "val_fpr": None,
                "test_fpr": fp_a / (fp_a + tn_a),
                "test_precision": tp_a / max(tp_a + fp_a, 1),
                "test_recall": tp_a / max(tp_a + fn_a, 1),
                "test_f1": (2 * tp_a) / max(2 * tp_a + fp_a + fn_a, 1),
                "test_fp": fp_a,
                "test_fn": fn_a,
                "test_alert_rate": (tp_a + fp_a) / len(ty),
                "test_binary_ap": test_ap,
            }
        )

        for target in fpr_targets:
            tau = _select_tau_for_target_fpr(vy, vs, target)
            vm = _eval_at_threshold(vy, vs, tau)
            tm = _eval_at_threshold(ty, ts, tau)
            rows.append(
                {
                    "model": label,
                    "operating_point": f"fpr_{target*100:.1f}pct",
                    "target_val_fpr": target,
                    "frozen_threshold": round(tau, 6),
                    "val_fpr": vm["fpr"],
                    "test_fpr": tm["fpr"],
                    "test_precision": tm["precision"],
                    "test_recall": tm["recall"],
                    "test_f1": tm["f1"],
                    "test_fp": tm["fp"],
                    "test_fn": tm["fn"],
                    "test_alert_rate": tm["alert_rate"],
                    "test_binary_ap": test_ap,
                }
            )
            print(
                f"{label} @ val_FPR<={target*100:.1f}% (tau={tau:.4f}): "
                f"test_FPR={tm['fpr']*100:.3f}%, P={tm['precision']:.4f}, R={tm['recall']:.4f}, "
                f"F1={tm['f1']:.4f}, FP={tm['fp']:,}, alert={tm['alert_rate']*100:.2f}%"
            )

    # Also verify CICIDS GNN probability availability & UNSW GNN availability
    gnn_note = {
        "cicids_gnn_probabilities_available": False,
        "unsw_gnn_probabilities_available": True,
        "unsw_gnn_dir": "member3/predictions/head_edge_attrTrue_winverse_sqrt_seed0_{val,test}",
        "cicids_gnn_argmax_confusion_available": "member3/results_cicids_episode/final_cicids_confusion_test.csv",
    }
    csv_lines = [ln.strip() for ln in (ROOT / "member3" / "results_cicids_episode" / "final_cicids_confusion_test.csv").read_text(encoding="utf-8").splitlines() if ln.strip()]
    mat = np.array([[int(x) for x in ln.split(",")] for ln in csv_lines[1:]], dtype=np.int64)
    tn_g = int(mat[0, 0])
    fp_g = int(mat[0, 1:].sum())
    fn_g = int(mat[1:, 0].sum())
    tp_g = int(mat[1:, 1:].sum())
    rows.append(
        {
            "model": "E-GraphSAGE+Attention (seed0/summary, full)",
            "operating_point": "multiclass_argmax",
            "target_val_fpr": None,
            "frozen_threshold": "argmax != 0 (no saved proba)",
            "val_fpr": None,
            "test_fpr": fp_g / (fp_g + tn_g),
            "test_precision": tp_g / (tp_g + fp_g),
            "test_recall": tp_g / (tp_g + fn_g),
            "test_f1": (2 * tp_g) / (2 * tp_g + fp_g + fn_g),
            "test_fp": fp_g,
            "test_fn": fn_g,
            "test_alert_rate": (tp_g + fp_g) / int(mat.sum()),
            "test_binary_ap": None,
        }
    )

    csv_p = out_dir / "operational_fpr_summary.csv"
    with open(csv_p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "operational_fpr_summary.json").write_text(
        json.dumps({"rows": rows, "pr_curves": pr_downsampled, "gnn_note": gnn_note}, indent=2),
        encoding="utf-8",
    )
    print(f"Saved operational FPR analysis to {csv_p}")


def run_minority_error_analysis() -> None:
    """Priority 5: Inspect per-class changes and top off-diagonal confusions on test."""
    out_dir = ROOT / "results" / "improvement_study" / "minority_error_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = {
        "rf_wt_100k": ROOT / "results" / "test_evaluation" / "cicids_episode" / "rf" / "metrics.json",
        "rf_unwt_100k": ROOT / "results" / "test_evaluation" / "cicids_episode_unweighted" / "rf" / "metrics.json",
        "rf_imp_500k": ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "rf" / "metrics.json",
        "xgb_wt_100k": ROOT / "results" / "test_evaluation" / "cicids_episode" / "xgb" / "metrics.json",
        "xgb_unwt_100k": ROOT / "results" / "test_evaluation" / "cicids_episode_unweighted" / "xgb" / "metrics.json",
        "xgb_imp_300k": ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "xgb" / "metrics.json",
        "xgb_imp_500k": ROOT / "results" / "improvement_study" / "xgb_500k_eval" / "test_eval" / "metrics.json",
        "mlp_wt_100k": ROOT / "results" / "test_evaluation" / "cicids_episode" / "mlp" / "metrics.json",
        "mlp_unwt_100k": ROOT / "results" / "test_evaluation" / "cicids_episode_unweighted" / "mlp" / "metrics.json",
        "mlp_imp_300k": ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "mlp" / "metrics.json",
    }
    loaded: Dict[str, Dict[str, Any]] = {}
    for k, p in regimes.items():
        loaded[k] = json.loads(p.read_text(encoding="utf-8"))["evaluation"]

    class_names = loaded["rf_imp_500k"]["class_names"]
    per_class_rows: List[Dict[str, Any]] = []
    for cname in class_names:
        row: Dict[str, Any] = {
            "class_name": cname,
            "test_support": loaded["rf_imp_500k"]["per_class"][cname]["support"],
        }
        for reg_name, m in loaded.items():
            pc = m["per_class"][cname]
            row[f"{reg_name}_prec"] = round(pc["precision"], 4)
            row[f"{reg_name}_rec"] = round(pc["recall"], 4)
            row[f"{reg_name}_f1"] = round(pc["f1"], 4)
        row["rf_f1_delta_imp_vs_wt"] = round(row["rf_imp_500k_f1"] - row["rf_wt_100k_f1"], 4)
        row["xgb_300k_f1_delta_vs_wt"] = round(row["xgb_imp_300k_f1"] - row["xgb_wt_100k_f1"], 4)
        row["xgb_500k_f1_delta_vs_wt"] = round(row["xgb_imp_500k_f1"] - row["xgb_wt_100k_f1"], 4)
        row["mlp_f1_delta_imp_vs_wt"] = round(row["mlp_imp_300k_f1"] - row["mlp_wt_100k_f1"], 4)
        per_class_rows.append(row)

    with open(out_dir / "per_class_comparison_all_regimes.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_class_rows[0].keys()))
        w.writeheader()
        w.writerows(per_class_rows)

    # Top off-diagonal confusions for the selected improved models on held-out test
    confusion_pairs: List[Dict[str, Any]] = []
    for key in ("rf_imp_500k", "xgb_imp_300k", "xgb_imp_500k", "mlp_imp_300k"):
        cm = np.array(loaded[key]["confusion_matrix"], dtype=np.int64)
        pairs = []
        for i, true_name in enumerate(class_names):
            row_sum = int(cm[i].sum())
            for j, pred_name in enumerate(class_names):
                if i != j and cm[i, j] > 0:
                    pairs.append(
                        {
                            "model": key,
                            "true_class": true_name,
                            "pred_class": pred_name,
                            "count": int(cm[i, j]),
                            "pct_of_true_class": round(100.0 * float(cm[i, j]) / max(row_sum, 1), 2),
                        }
                    )
        pairs.sort(key=lambda r: -r["count"])
        confusion_pairs.extend(pairs[:15])

        # Also log worst recall classes
        weakest = sorted(
            [
                {
                    "class": c,
                    "support": loaded[key]["per_class"][c]["support"],
                    "recall": round(loaded[key]["per_class"][c]["recall"], 4),
                    "precision": round(loaded[key]["per_class"][c]["precision"], 4),
                    "f1": round(loaded[key]["per_class"][c]["f1"], 4),
                }
                for c in class_names
                if c != "Benign"
            ],
            key=lambda r: r["recall"],
        )
        (out_dir / f"{key}_weakest_classes.json").write_text(json.dumps(weakest, indent=2), encoding="utf-8")

    with open(out_dir / "top_confusion_pairs.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(confusion_pairs[0].keys()))
        w.writeheader()
        w.writerows(confusion_pairs)
    print(f"Saved minority error analysis to {out_dir}")


def main() -> None:
    run_fpr_analysis()
    run_minority_error_analysis()


if __name__ == "__main__":
    main()
