"""Phase 10: Recompute every metric and confusion matrix from saved predictions.npz."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import confusion_matrix

from src.eval.metrics import compute_metrics, compute_proba_metrics


ROOT = Path(__file__).resolve().parents[1]

DET_SCALAR_KEYS = [
    "n_samples",
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1",
    "binary_precision",
    "binary_recall",
    "binary_f1",
]


def _audit_single_dir(run_dir: Path) -> Dict[str, Any]:
    metrics_path = run_dir / "metrics.json"
    npz_path = run_dir / "predictions.npz"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    if "validation" in payload:
        reported = payload["validation"]
        metrics_key = "validation"
    elif "evaluation" in payload:
        reported = payload["evaluation"]
        metrics_key = "evaluation"
    elif "n_samples" in payload:
        reported = payload
        metrics_key = "binary_transfer"
    else:
        raise KeyError(f"Neither 'validation', 'evaluation', nor binary 'n_samples' found in {metrics_path}")

    npz = np.load(npz_path, allow_pickle=False)
    y_bin_true = npz["y_true_binary"].astype(np.int64)
    y_bin_pred = npz["y_pred_binary"].astype(np.int64)
    y_proba = npz["y_proba_multiclass"]
    if metrics_key == "binary_transfer":
        y_true = y_bin_true
        y_pred = y_bin_pred
        class_names = ["Benign", "Attack"]
        benign_id = 0
    else:
        y_true = npz["y_true_multiclass"].astype(np.int64)
        y_pred = npz["y_pred_multiclass"].astype(np.int64)
        class_names = [str(x) for x in npz["class_names"]]
        benign_id = int(npz["benign_class_id"])

    recomputed = compute_metrics(
        y_true,
        y_pred,
        class_names=class_names,
        binary_true=y_bin_true,
        binary_pred=y_bin_pred,
        benign_id=benign_id,
    )
    proba_metrics = compute_proba_metrics(
        y_true,
        y_proba,
        class_names=class_names,
        benign_id=benign_id,
        binary_true=y_bin_true,
    )
    recomputed["binary_average_precision"] = proba_metrics["binary_average_precision"]

    max_det_diff = 0.0
    worst_det_key = ""
    for k in DET_SCALAR_KEYS:
        diff = abs(float(recomputed[k]) - float(reported[k]))
        if diff > max_det_diff:
            max_det_diff = diff
            worst_det_key = k
    ap_diff = abs(float(recomputed["binary_average_precision"]) - float(reported["binary_average_precision"]))

    cm_rep = np.array(reported["confusion_matrix"], dtype=np.int64)
    cm_rec = np.array(recomputed["confusion_matrix"], dtype=np.int64)
    cm_max_diff = int(np.max(np.abs(cm_rep - cm_rec)))

    bin_cm_rec = confusion_matrix(y_bin_true, y_bin_pred, labels=[0, 1]).astype(np.int64)
    bin_csv_path = run_dir / "confusion_matrix_binary.csv"
    if bin_csv_path.exists():
        lines = [line.strip().split(",") for line in bin_csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        bin_cm_rep = np.array(
            [
                [int(lines[1][1]), int(lines[1][2])],
                [int(lines[2][1]), int(lines[2][2])],
            ],
            dtype=np.int64,
        )
        bin_cm_max_diff = int(np.max(np.abs(bin_cm_rep - bin_cm_rec)))
    else:
        derived = np.array(
            [
                [int(cm_rep[benign_id, benign_id]), int(cm_rep[benign_id].sum() - cm_rep[benign_id, benign_id])],
                [int(cm_rep[:, benign_id].sum() - cm_rep[benign_id, benign_id]), int(cm_rep.sum() - cm_rep[benign_id].sum() - cm_rep[:, benign_id].sum() + cm_rep[benign_id, benign_id])],
            ],
            dtype=np.int64,
        )
        bin_cm_max_diff = int(np.max(np.abs(derived - bin_cm_rec)))

    # float32 storage of y_proba in predictions.npz can create ties near P(Benign)=1.0, shifting AP by up to ~3e-3.
    ok = (max_det_diff < 1e-12) and (ap_diff < 5e-3) and (cm_max_diff == 0) and (bin_cm_max_diff == 0)
    return {
        "run_dir": str(run_dir.relative_to(ROOT)),
        "metrics_key": metrics_key,
        "n_samples": int(len(y_true)),
        "max_det_scalar_diff": float(max_det_diff),
        "worst_det_key": worst_det_key,
        "binary_ap_diff_float32_npz": float(ap_diff),
        "cm_max_diff": cm_max_diff,
        "bin_cm_max_diff": bin_cm_max_diff,
        "status": "PASS" if ok else "FAIL",
    }


def main() -> None:
    roots = [
        ROOT / "results" / "test_evaluation" / "cicids_episode_unweighted",
        ROOT / "results" / "test_evaluation" / "cicids_episode_improved",
        ROOT / "results" / "improvement_study",
    ]
    run_dirs: List[Path] = []
    for base in roots:
        if not base.exists():
            continue
        for metrics_file in sorted(base.rglob("metrics.json")):
            run_dir = metrics_file.parent
            if (run_dir / "predictions.npz").exists():
                run_dirs.append(run_dir)

    rows = []
    for idx, d in enumerate(run_dirs, start=1):
        row = _audit_single_dir(d)
        rows.append(row)
        print(
            f"[{idx}/{len(run_dirs)}] {row['run_dir']} -> "
            f"det_diff={row['max_det_scalar_diff']:.1e}, "
            f"ap_diff={row['binary_ap_diff_float32_npz']:.1e}, "
            f"{row['status']}"
        )
    out_csv = ROOT / "results" / "improvement_study" / "recomputation_audit.csv"
    out_json = ROOT / "results" / "improvement_study" / "recomputation_audit.json"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(out_csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)

    n_fail = sum(1 for r in rows if r["status"] != "PASS")
    worst_det = max((r["max_det_scalar_diff"] for r in rows), default=0.0)
    worst_ap = max((r["binary_ap_diff_float32_npz"] for r in rows), default=0.0)
    print(f"Audited {len(rows)} prediction artifacts -> fails={n_fail}, max_det_diff={worst_det:.3e}, max_ap_diff={worst_ap:.3e}")
    if n_fail > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
