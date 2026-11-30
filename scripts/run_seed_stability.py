"""Phase 6: 3-seed stability evaluation on validation-selected improved baselines.

Trains/reuses seeds (e.g., 42, 43, 44) for frozen validation-selected configs
of Random Forest, XGBoost, and PyTorch MLP, evaluates both validation and (once
configs are frozen) held-out test via src.eval.evaluate_checkpoint, and
summarizes mean +/- std across seeds.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "rf": {
        "module": "src.baselines.train_rf",
        "ckpt_name": "model.joblib",
        "extra_args": [
            "--n_estimators",
            "50",
            "--max_depth",
            "15",
            "--min_samples_leaf",
            "2",
        ],
    },
    "xgb": {
        "module": "src.baselines.train_xgb",
        "ckpt_name": "model.joblib",
        "extra_args": [
            "--n_estimators",
            "50",
            "--max_depth",
            "6",
            "--learning_rate",
            "0.1",
        ],
    },
    "mlp": {
        "module": "src.baselines.train_mlp",
        "ckpt_name": "model.pt",
        "extra_args": [
            "--hidden1",
            "64",
            "--hidden2",
            "32",
            "--dropout",
            "0.2",
            "--batch_size",
            "512",
            "--max_epochs",
            "10",
            "--patience",
            "3",
            "--learning_rate",
            "0.001",
        ],
    },
}

METRIC_KEYS = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
    "binary_precision",
    "binary_recall",
    "binary_f1",
    "binary_average_precision",
]


def _find_existing_train_dir(model: str, alpha: float, budget: int, seed: int) -> Path | None:
    ckpt_name = MODEL_SPECS[model]["ckpt_name"]
    budget_k = f"{budget // 1000}k"
    candidates = [
        ROOT
        / "results"
        / "improvement_study"
        / "budget_scaling"
        / f"{model}_{budget_k}_alpha_{alpha}_seed_{seed}",
    ]
    if budget == 100000 and seed == 42:
        candidates.append(
            ROOT / "results" / "improvement_study" / "weighting_sweep" / model / f"alpha_{alpha}"
        )
    for cand in candidates:
        if (cand / ckpt_name).exists() and (cand / "metrics.json").exists():
            return cand
    return None


def _run_cmd(cmd: List[str], env: Dict[str, str]) -> None:
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def _format_row(
    model: str,
    alpha: float,
    budget: int,
    seed: int,
    split: str,
    metrics_dict: Dict[str, Any],
    source_dir: Path,
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "model": model,
        "weight_alpha": alpha,
        "budget": budget,
        "seed": seed,
        "split": split,
    }
    for key in METRIC_KEYS:
        row[key] = float(metrics_dict[key])
    row["artifact_dir"] = str(source_dir.relative_to(ROOT))
    return row


def run_stability(args: argparse.Namespace) -> None:
    env = os.environ.copy()
    mpl_dir = ROOT / "results" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl_dir)

    configs = [
        ("rf", args.rf_alpha, args.rf_budget),
        ("xgb", args.xgb_alpha, args.xgb_budget),
        ("mlp", args.mlp_alpha, args.mlp_budget),
    ]

    args.output_root.mkdir(parents=True, exist_ok=True)
    run_rows: List[Dict[str, Any]] = []

    for model, alpha, budget in configs:
        spec = MODEL_SPECS[model]
        ckpt_name = spec["ckpt_name"]
        cfg_dir = args.output_root / f"{model}_{budget // 1000}k_alpha_{alpha}"

        for seed in args.seeds:
            seed_dir = cfg_dir / f"seed_{seed}"
            local_train_dir = seed_dir / "train_val"
            existing_dir = _find_existing_train_dir(model, alpha, budget, seed)

            if existing_dir is not None and not args.force_retrain:
                train_dir = existing_dir
                print(f"[REUSE] {model} alpha={alpha} budget={budget} seed={seed}: {train_dir}")
            elif (local_train_dir / ckpt_name).exists() and (local_train_dir / "metrics.json").exists() and not args.force_retrain:
                train_dir = local_train_dir
                print(f"[SKIP] {model} alpha={alpha} budget={budget} seed={seed}: {train_dir}")
            else:
                local_train_dir.mkdir(parents=True, exist_ok=True)
                train_cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    spec["module"],
                    "--dataset",
                    "cicids_episode",
                    "--data-root",
                    str(ROOT / "data"),
                    "--seed",
                    str(seed),
                    "--max_samples",
                    str(budget),
                    "--weight-alpha",
                    str(alpha),
                    "--output-dir",
                    str(local_train_dir),
                    *spec["extra_args"],
                ]
                print(f"[TRAIN] {model} alpha={alpha} budget={budget} seed={seed} -> {local_train_dir}")
                _run_cmd(train_cmd, env)
                train_dir = local_train_dir

            with open(train_dir / "metrics.json", "r", encoding="utf-8") as fh:
                val_payload = json.load(fh)
            run_rows.append(
                _format_row(
                    model,
                    alpha,
                    budget,
                    seed,
                    "val",
                    val_payload["validation"],
                    train_dir,
                )
            )

            if args.evaluate_test:
                test_dir = seed_dir / "test_eval"
                test_metrics_path = test_dir / "metrics.json"
                if test_metrics_path.exists() and not args.force_eval:
                    print(f"[SKIP TEST] {model} seed={seed}: {test_dir}")
                else:
                    test_dir.mkdir(parents=True, exist_ok=True)
                    eval_cmd = [
                        sys.executable,
                        "-u",
                        "-m",
                        "src.eval.evaluate_checkpoint",
                        "--model",
                        model,
                        "--dataset",
                        "cicids_episode",
                        "--checkpoint",
                        str(train_dir / ckpt_name),
                        "--split",
                        "test",
                        "--output-dir",
                        str(test_dir),
                        "--data-root",
                        str(ROOT / "data"),
                        "--confirm-test",
                    ]
                    print(f"[TEST EVAL] {model} alpha={alpha} budget={budget} seed={seed} -> {test_dir}")
                    _run_cmd(eval_cmd, env)
                with open(test_metrics_path, "r", encoding="utf-8") as fh:
                    test_payload = json.load(fh)
                run_rows.append(
                    _format_row(
                        model,
                        alpha,
                        budget,
                        seed,
                        "test",
                        test_payload["evaluation"],
                        test_dir,
                    )
                )

    runs_csv = args.output_root / "seed_stability_runs.csv"
    if run_rows:
        with open(runs_csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(run_rows[0].keys()))
            writer.writeheader()
            writer.writerows(run_rows)

    summary_rows: List[Dict[str, Any]] = []
    for model, alpha, budget in configs:
        splits = ["val", "test"] if args.evaluate_test else ["val"]
        for split in splits:
            subset = [
                r
                for r in run_rows
                if r["model"] == model and r["split"] == split
            ]
            if not subset:
                continue
            srow: Dict[str, Any] = {
                "model": model,
                "weight_alpha": alpha,
                "budget": budget,
                "split": split,
                "n_seeds": len(subset),
                "seeds": ",".join(str(r["seed"]) for r in subset),
            }
            for key in METRIC_KEYS:
                vals = [r[key] for r in subset]
                mean_v = statistics.mean(vals)
                std_v = statistics.stdev(vals) if len(vals) > 1 else 0.0
                srow[f"{key}_mean"] = mean_v
                srow[f"{key}_std"] = std_v
                srow[f"{key}_fmt"] = f"{mean_v:.4f} +/- {std_v:.4f}"
            summary_rows.append(srow)

    summary_csv = args.output_root / "seed_stability_summary.csv"
    summary_json = args.output_root / "seed_stability_summary.json"
    if summary_rows:
        with open(summary_csv, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        with open(summary_json, "w", encoding="utf-8") as fh:
            json.dump({"runs": run_rows, "summary": summary_rows}, fh, indent=2)
    print(f"Saved 3-seed stability results to {summary_csv}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 6 multi-seed stability on selected CICIDS configs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--rf-alpha", type=float, default=0.5)
    parser.add_argument("--xgb-alpha", type=float, default=0.5)
    parser.add_argument("--mlp-alpha", type=float, default=0.25)
    parser.add_argument("--rf-budget", type=int, default=500000)
    parser.add_argument("--xgb-budget", type=int, default=300000)
    parser.add_argument("--mlp-budget", type=int, default=300000)
    parser.add_argument("--evaluate-test", action="store_true")
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument("--force-eval", action="store_true")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "improvement_study" / "seed_stability",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_stability(args)


if __name__ == "__main__":
    main()
