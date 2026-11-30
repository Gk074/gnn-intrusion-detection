"""Phase 8: Mirror frozen seed=42 improved test artifacts and evaluate val-selected thresholds."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
from typing import Any, Dict, List

from src.eval.threshold_analysis import analyze_model_pair


ROOT = Path(__file__).resolve().parents[1]

IMPROVED_MODELS: List[Dict[str, Any]] = [
    {
        "key": "rf",
        "label": "RF Improved (alpha=0.5, 500K)",
        "val_dir": ROOT / "results" / "improvement_study" / "budget_scaling" / "rf_500k_alpha_0.5_seed_42",
        "test_dir": ROOT / "results" / "improvement_study" / "seed_stability" / "rf_500k_alpha_0.5" / "seed_42" / "test_eval",
        "mirror_dir": ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "rf",
    },
    {
        "key": "xgb",
        "label": "XGBoost Improved (alpha=0.5, 300K)",
        "val_dir": ROOT / "results" / "improvement_study" / "budget_scaling" / "xgb_300k_alpha_0.5_seed_42",
        "test_dir": ROOT / "results" / "improvement_study" / "seed_stability" / "xgb_300k_alpha_0.5" / "seed_42" / "test_eval",
        "mirror_dir": ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "xgb",
    },
    {
        "key": "mlp",
        "label": "MLP Improved (alpha=0.25, 300K)",
        "val_dir": ROOT / "results" / "improvement_study" / "budget_scaling" / "mlp_300k_alpha_0.25_seed_42",
        "test_dir": ROOT / "results" / "improvement_study" / "seed_stability" / "mlp_300k_alpha_0.25" / "seed_42" / "test_eval",
        "mirror_dir": ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "mlp",
    },
]


def main() -> None:
    threshold_results: List[Dict[str, Any]] = []
    flat_rows: List[Dict[str, Any]] = []

    for spec in IMPROVED_MODELS:
        test_dir = spec["test_dir"]
        mirror_dir = spec["mirror_dir"]
        if not (test_dir / "metrics.json").exists():
            raise FileNotFoundError(f"Missing frozen test evaluation: {test_dir}")

        if mirror_dir.exists():
            shutil.rmtree(mirror_dir)
        shutil.copytree(test_dir, mirror_dir)
        print(f"Mirrored {test_dir} -> {mirror_dir}")

        res, _ = analyze_model_pair(
            spec["label"],
            spec["val_dir"] / "predictions.npz",
            mirror_dir / "predictions.npz",
        )
        threshold_results.append(res)
        flat_rows.append(
            {
                "model": spec["label"],
                "key": spec["key"],
                "chosen_threshold": res["chosen_threshold"],
                "val_default_bin_prec": res["val"]["default_argmax"]["binary_precision"],
                "val_default_bin_rec": res["val"]["default_argmax"]["binary_recall"],
                "val_default_bin_f1": res["val"]["default_argmax"]["binary_f1"],
                "val_tuned_bin_prec": res["val"]["tuned"]["binary_precision"],
                "val_tuned_bin_rec": res["val"]["tuned"]["binary_recall"],
                "val_tuned_bin_f1": res["val"]["tuned"]["binary_f1"],
                "test_default_bin_prec": res["test"]["default_argmax"]["binary_precision"],
                "test_default_bin_rec": res["test"]["default_argmax"]["binary_recall"],
                "test_default_bin_f1": res["test"]["default_argmax"]["binary_f1"],
                "test_tuned_bin_prec": res["test"]["tuned"]["binary_precision"],
                "test_tuned_bin_rec": res["test"]["tuned"]["binary_recall"],
                "test_tuned_bin_f1": res["test"]["tuned"]["binary_f1"],
                "test_binary_ap": res["test"]["binary_ap"],
                "test_delta_fp": res["test"]["delta_fp"],
                "test_delta_fn": res["test"]["delta_fn"],
            }
        )

    out_json = ROOT / "results" / "improvement_study" / "improved_models_threshold_analysis.json"
    out_csv = ROOT / "results" / "improvement_study" / "improved_models_threshold_analysis.csv"
    out_json.write_text(json.dumps(threshold_results, indent=2), encoding="utf-8")
    if flat_rows:
        with open(out_csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(flat_rows[0].keys()))
            writer.writeheader()
            writer.writerows(flat_rows)
    print(f"Saved improved threshold summary to {out_csv}")


if __name__ == "__main__":
    main()
