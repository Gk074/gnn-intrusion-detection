"""Priority 4: Zero-shot cross-dataset transfer for improved CICIDS checkpoints
and source-validation-thresholded transfer in both directions.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import average_precision_score

from src.eval.threshold_analysis import select_threshold_on_validation, verify_and_extract_attack_proba


ROOT = Path(__file__).resolve().parents[1]


def _select_source_val_tau(val_npz_path: Path) -> Dict[str, Any]:
    """Choose tau* strictly on the source dataset's own validation predictions."""
    z = np.load(val_npz_path, allow_pickle=False)
    cnames = [str(x) for x in z["class_names"]]
    benign_id = int(z["benign_class_id"]) if "benign_class_id" in z else cnames.index("Benign")
    y_bin = z["y_true_binary"].astype(np.int64)
    scores, _ = verify_and_extract_attack_proba(z["y_proba_multiclass"], cnames, benign_id)
    best_tau, best_row, _ = select_threshold_on_validation(y_bin, scores)
    return {
        "tau": float(best_tau),
        "source_val_bin_f1": float(best_row["binary_f1"]),
        "source_val_bin_prec": float(best_row["binary_precision"]),
        "source_val_bin_rec": float(best_row["binary_recall"]),
    }


def _eval_transfer_npz(npz_path: Path, tau: float | None = None) -> Dict[str, Any]:
    """Compute binary Precision, Recall, F1, AP, and FPR from transfer predictions.npz."""
    z = np.load(npz_path, allow_pickle=False)
    y_true = z["y_true_binary"].astype(np.int64)
    proba = z["y_proba_multiclass"]
    # For cross_dataset.py exports, column 1 is 1 - P(source Benign) and column 0 is P(source Benign).
    # For full-class arrays, extract 1 - P(benign_class_id).
    if proba.shape[1] == 2 and "source_benign_id" not in z:
        scores = np.clip(proba[:, 1].astype(np.float64), 0.0, 1.0)
    else:
        cnames = [str(x) for x in z["class_names"]]
        bid = int(z["benign_class_id"]) if "benign_class_id" in z else cnames.index("Benign")
        scores, _ = verify_and_extract_attack_proba(proba, cnames, bid)

    if tau is None:
        y_pred = z["y_pred_binary"].astype(np.int64)
    else:
        y_pred = (scores >= tau).astype(np.int64)

    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    acc = (tp + tn) / max(len(y_true), 1)
    ap = float(average_precision_score(y_true, scores))
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float(acc),
        "binary_precision": float(prec),
        "binary_recall": float(rec),
        "binary_f1": float(f1),
        "binary_ap": ap,
        "fpr": float(fpr),
        "fp": fp,
        "fn": fn,
    }


def _run_cmd(cmd: List[str], env: Dict[str, str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def main() -> None:
    env = os.environ.copy()
    mpl_dir = ROOT / "results" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl_dir)

    out_root = ROOT / "results" / "improvement_study" / "cross_dataset_v2"
    out_root.mkdir(parents=True, exist_ok=True)

    # 1. Compute source-validation thresholds strictly on UNSW validation & CICIDS validation
    unsw_taus = {
        m: _select_source_val_tau(ROOT / "results" / "experiments" / "unsw_full_seed42" / m / "predictions.npz")
        for m in ("rf", "xgb", "mlp")
    }
    cicids_baseline_taus = {
        m: _select_source_val_tau(ROOT / "results" / "experiments" / "cicids_episode_100k_seed42" / m / "predictions.npz")
        for m in ("rf", "xgb", "mlp")
    }
    improved_specs = [
        {
            "key": "rf_500k",
            "model": "rf",
            "label": "RF Improved (alpha=0.5, 500K)",
            "ckpt": ROOT / "results" / "improvement_study" / "budget_scaling" / "rf_500k_alpha_0.5_seed_42" / "model.joblib",
            "val_npz": ROOT / "results" / "improvement_study" / "budget_scaling" / "rf_500k_alpha_0.5_seed_42" / "predictions.npz",
        },
        {
            "key": "xgb_300k",
            "model": "xgb",
            "label": "XGB Improved (alpha=0.5, 300K)",
            "ckpt": ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_300k_alpha_0.5_seed_42" / "model.joblib",
            "val_npz": ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_300k_alpha_0.5_seed_42" / "predictions.npz",
        },
        {
            "key": "xgb_500k",
            "model": "xgb",
            "label": "XGB Improved (alpha=0.5, 500K)",
            "ckpt": ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_500k_alpha_0.5_seed_42" / "model.joblib",
            "val_npz": ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_500k_alpha_0.5_seed_42" / "predictions.npz",
        },
        {
            "key": "mlp_300k",
            "model": "mlp",
            "label": "MLP Improved (alpha=0.25, 300K)",
            "ckpt": ROOT / "results" / "improvement_study" / "budget_scaling" / "mlp_300k_alpha_0.25_seed_42" / "model.pt",
            "val_npz": ROOT / "results" / "improvement_study" / "budget_scaling" / "mlp_300k_alpha_0.25_seed_42" / "predictions.npz",
        },
    ]
    for spec in improved_specs:
        spec["source_tau"] = _select_source_val_tau(spec["val_npz"])

    # 2. Run zero-shot CICIDS (improved) -> UNSW on val & test via src.eval.cross_dataset
    rows: List[Dict[str, Any]] = []
    for spec in improved_specs:
        for split in ("val", "test"):
            dest = out_root / f"cicids_to_unsw_{split}" / spec["key"]
            npz_out = dest / "predictions.npz"
            if not npz_out.exists():
                dest.mkdir(parents=True, exist_ok=True)
                cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "src.eval.cross_dataset",
                    "--model",
                    spec["model"],
                    "--source-dataset",
                    "cicids_episode",
                    "--target-dataset",
                    "unsw",
                    "--checkpoint",
                    str(spec["ckpt"]),
                    "--split",
                    split,
                    "--output-dir",
                    str(dest),
                    "--source-data-root",
                    str(ROOT / "data"),
                    "--target-data-root",
                    str(ROOT / "graph_data_bundle" / "data"),
                ]
                if split == "test":
                    cmd.append("--confirm-test")
                print(f"[TRANSFER] {spec['label']} -> UNSW ({split})")
                _run_cmd(cmd, env)
            else:
                print(f"[REUSE TRANSFER] {dest}")

            for rule_name, tau_val in (("source_argmax", None), ("source_val_tau", spec["source_tau"]["tau"])):
                m = _eval_transfer_npz(npz_out, tau=tau_val)
                rows.append(
                    {
                        "direction": "CICIDS -> UNSW",
                        "regime": spec["label"],
                        "decision_rule": rule_name,
                        "source_val_tau": tau_val if tau_val is not None else "argmax",
                        "target_split": split,
                        **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()},
                    }
                )

    # 3. Evaluate previous Baseline Transfer + source-validation thresholds on BOTH directions using saved predictions.npz
    for split in ("val", "test"):
        for model_key, disp in (("rf", "RF Baseline (100K, weighted)"), ("xgb", "XGB Baseline (100K, weighted)"), ("mlp", "MLP Baseline (100K, weighted)")):
            # CICIDS (100K weighted) -> UNSW
            c2u_npz = ROOT / "results" / "cross_dataset_episode" / f"cicids_to_unsw_{split}" / model_key / "predictions.npz"
            for rule_name, tau_val in (("source_argmax", None), ("source_val_tau", cicids_baseline_taus[model_key]["tau"])):
                m = _eval_transfer_npz(c2u_npz, tau=tau_val)
                rows.append(
                    {
                        "direction": "CICIDS -> UNSW",
                        "regime": disp,
                        "decision_rule": rule_name,
                        "source_val_tau": tau_val if tau_val is not None else "argmax",
                        "target_split": split,
                        **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()},
                    }
                )

            # UNSW (full seed42) -> CICIDS (episode)
            u2c_npz = ROOT / "results" / "cross_dataset_episode" / f"unsw_to_cicids_{split}" / model_key / "predictions.npz"
            unsw_disp = disp.replace("100K, weighted", "UNSW full, weighted")
            for rule_name, tau_val in (("source_argmax", None), ("source_val_tau", unsw_taus[model_key]["tau"])):
                m = _eval_transfer_npz(u2c_npz, tau=tau_val)
                rows.append(
                    {
                        "direction": "UNSW -> CICIDS",
                        "regime": unsw_disp,
                        "decision_rule": rule_name,
                        "source_val_tau": tau_val if tau_val is not None else "argmax",
                        "target_split": split,
                        **{k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()},
                    }
                )

    csv_path = out_root / "cross_dataset_v2_summary.csv"
    json_path = out_root / "cross_dataset_v2_summary.json"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    json_path.write_text(
        json.dumps(
            {
                "unsw_source_val_taus": unsw_taus,
                "cicids_baseline_source_val_taus": cicids_baseline_taus,
                "cicids_improved_source_val_taus": {s["key"]: s["source_tau"] for s in improved_specs},
                "rows": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved updated cross-dataset transfer summary to {csv_path}")


if __name__ == "__main__":
    main()
