"""Controlled Phase 4 class-weighting sweep: weight_c = (N / (K * count_c)) ** alpha.

Loads the exact 100K training subsample (seed=42) and full validation split once
so every alpha variant (0.0, 0.25, 0.5, 1.0) trains on identical sampled flows and
identical hyperparameters without modifying architecture or random seeds.
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_curve
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset

from src.baselines.common import compute_alpha_class_weights, compute_sample_weights_from_alpha
from src.baselines.data_loader import DataLoader
from src.baselines.eval_utils import (
    XGBModelWrapper,
    align_probabilities,
    plot_confusion_matrix,
    plot_pr_curve,
    save_predictions_npz,
    write_confusion_csv,
    write_csv,
    write_json,
    write_normalized_confusion_csv,
    write_per_class_csv,
    write_pr_curve_csv,
)
from src.baselines.mlp_model import MLP
from src.eval.metrics import compute_metrics, compute_proba_metrics

ALPHAS = [0.0, 0.25, 0.5, 1.0]


def _save_run_artifacts(
    out_dir: Path,
    model_name: str,
    alpha: float,
    loader: DataLoader,
    train_meta: Dict[str, Any],
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_val_multi: np.ndarray,
    y_val_bin: np.ndarray,
    graph_id_val: np.ndarray,
    edge_id_val: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    train_time: float,
    eval_time: float,
    train_hash: str,
    hyperparams: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    y_pred_bin = (y_pred != loader.benign_id).astype(np.int64)
    binary_score = 1.0 - y_proba[:, loader.benign_id]
    precision_vals, recall_vals, thr_vals = precision_recall_curve(y_val_bin, binary_score)

    val_metrics = compute_metrics(
        y_val_multi,
        y_pred,
        loader.class_names,
        binary_true=y_val_bin,
        binary_pred=y_pred_bin,
        benign_id=loader.benign_id,
    )
    val_metrics.update(
        compute_proba_metrics(
            y_val_multi,
            y_proba,
            loader.class_names,
            benign_id=loader.benign_id,
            binary_true=y_val_bin,
        )
    )

    write_json(
        out_dir / "metrics.json",
        {
            "validation": val_metrics,
            "train_time_seconds": train_time,
            "eval_time_seconds_val": eval_time,
        },
    )
    flat = {k: v for k, v in val_metrics.items() if not isinstance(v, (list, dict))}
    flat["train_time_seconds"] = train_time
    flat["eval_time_seconds_val"] = eval_time
    write_csv(out_dir / "metrics.csv", flat)
    write_per_class_csv(out_dir / "per_class_metrics.csv", val_metrics["per_class"])
    write_confusion_csv(out_dir / "confusion_matrix.csv", val_metrics["confusion_matrix"], loader.class_names)
    write_normalized_confusion_csv(out_dir / "confusion_matrix_normalized.csv", val_metrics["confusion_matrix"], loader.class_names)
    plot_confusion_matrix(out_dir / "confusion_matrix_binary.png", confusion_matrix(y_val_bin, y_pred_bin).tolist(), ["Benign", "Attack"], title=f"{model_name.upper()} alpha={alpha} Binary CM")
    write_confusion_csv(out_dir / "confusion_matrix_binary.csv", confusion_matrix(y_val_bin, y_pred_bin).tolist(), ["Benign", "Attack"])
    write_pr_curve_csv(out_dir / "precision_recall_curve.csv", precision_vals, recall_vals, thr_vals)
    plot_pr_curve(out_dir / "precision_recall_curve.png", precision_vals, recall_vals, title=f"{model_name.upper()} alpha={alpha} PR")

    save_predictions_npz(
        out_dir / "predictions.npz",
        y_true_multiclass=y_val_multi,
        y_pred_multiclass=y_pred,
        y_true_binary=y_val_bin,
        y_pred_binary=y_pred_bin,
        y_proba_multiclass=y_proba,
        graph_id=graph_id_val,
        edge_id=edge_id_val,
        class_names=loader.class_names,
        benign_class_id=loader.benign_id,
        dataset="cicids",
        split="val",
    )

    run_cfg = {
        "dataset": "CICIDS",
        "split_name": "graphs_cicids_episode",
        "model": model_name,
        "weight_alpha": alpha,
        "train_matrix_shape": {"rows": int(X_train.shape[0]), "cols": int(X_train.shape[1])},
        "train_sample_sha256": train_hash,
        "sampled_train_class_distribution": train_meta.get("sampled_class_counts", {}),
        "hyperparameters": hyperparams,
        "timings_seconds": {"train": train_time, "eval_val": eval_time},
    }
    write_json(out_dir / "run_config.json", run_cfg)
    return val_metrics


def main() -> None:
    seed = 42
    max_samples = 100_000
    base_out = Path("results/improvement_study/weighting_sweep")
    base_out.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(data_root=Path("data"), split_name="graphs_cicids_episode", seed=seed)
    num_classes = len(loader.class_names)
    print("[INFO] Loading 100K training sample (seed=42) and full validation split once...")
    X_train, y_train_multi, train_meta = loader.load_training(max_samples=max_samples)
    X_val, y_val_multi, y_val_bin, graph_id_val, edge_id_val = loader.load_split_with_ids("val")
    train_hash = hashlib.sha256(X_train.tobytes() + y_train_multi.tobytes()).hexdigest()
    print(f"[INFO] Loaded X_train={X_train.shape}, X_val={X_val.shape}, sample_hash={train_hash[:12]}")

    summary_rows: List[Dict[str, Any]] = []

    # 1. Random Forest sweep
    for alpha in ALPHAS:
        out_dir = base_out / "rf" / f"alpha_{alpha}"
        if (out_dir / "metrics.json").is_file():
            print(f"[SKIP] {out_dir} exists")
            val_m = json.loads((out_dir / "metrics.json").read_text())["validation"]
        else:
            print(f"[RUN] RF alpha={alpha}")
            sw = None if alpha == 0.0 else compute_sample_weights_from_alpha(y_train_multi, num_classes, alpha)
            rf = RandomForestClassifier(
                n_estimators=50,
                max_depth=15,
                min_samples_leaf=2,
                n_jobs=4,
                class_weight=None,
                random_state=seed,
            )
            t0 = time.time()
            rf.fit(X_train, y_train_multi, sample_weight=sw)
            tr_t = time.time() - t0
            t1 = time.time()
            y_pred = rf.predict(X_val)
            y_proba = align_probabilities(rf.predict_proba(X_val), rf.classes_, num_classes)
            ev_t = time.time() - t1
            val_m = _save_run_artifacts(
                out_dir, "rf", alpha, loader, train_meta, X_train, X_val, y_val_multi, y_val_bin,
                graph_id_val, edge_id_val, y_pred, y_proba, tr_t, ev_t, train_hash,
                {"seed": seed, "n_estimators": 50, "max_depth": 15, "min_samples_leaf": 2, "weight_alpha": alpha},
            )
            joblib.dump(rf, out_dir / "model.joblib")
        summary_rows.append({
            "model": "Random Forest", "alpha": alpha, "train_hash": train_hash[:12],
            "accuracy": val_m["accuracy"], "macro_f1": val_m["macro_f1"], "weighted_f1": val_m["weighted_f1"],
            "binary_precision": val_m["binary_precision"], "binary_recall": val_m["binary_recall"],
            "binary_f1": val_m["binary_f1"], "binary_average_precision": val_m["binary_average_precision"],
        })

    # 2. XGBoost sweep
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train_multi)
    for alpha in ALPHAS:
        out_dir = base_out / "xgb" / f"alpha_{alpha}"
        if (out_dir / "metrics.json").is_file():
            print(f"[SKIP] {out_dir} exists")
            val_m = json.loads((out_dir / "metrics.json").read_text())["validation"]
        else:
            print(f"[RUN] XGBoost alpha={alpha}")
            sw = None if alpha == 0.0 else compute_sample_weights_from_alpha(y_train_enc, len(le.classes_), alpha)
            clf = xgb.XGBClassifier(
                objective="multi:softprob",
                num_class=len(le.classes_),
                n_estimators=50,
                max_depth=6,
                learning_rate=0.1,
                tree_method="hist",
                n_jobs=4,
                seed=seed,
            )
            t0 = time.time()
            clf.fit(X_train, y_train_enc, sample_weight=sw)
            tr_t = time.time() - t0
            wrapped = XGBModelWrapper(clf, le, num_classes)
            t1 = time.time()
            y_pred = wrapped.predict(X_val)
            y_proba = wrapped.predict_proba(X_val)
            ev_t = time.time() - t1
            val_m = _save_run_artifacts(
                out_dir, "xgb", alpha, loader, train_meta, X_train, X_val, y_val_multi, y_val_bin,
                graph_id_val, edge_id_val, y_pred, y_proba, tr_t, ev_t, train_hash,
                {"seed": seed, "n_estimators": 50, "max_depth": 6, "learning_rate": 0.1, "weight_alpha": alpha},
            )
            joblib.dump(wrapped, out_dir / "model.joblib")
        summary_rows.append({
            "model": "XGBoost", "alpha": alpha, "train_hash": train_hash[:12],
            "accuracy": val_m["accuracy"], "macro_f1": val_m["macro_f1"], "weighted_f1": val_m["weighted_f1"],
            "binary_precision": val_m["binary_precision"], "binary_recall": val_m["binary_recall"],
            "binary_f1": val_m["binary_f1"], "binary_average_precision": val_m["binary_average_precision"],
        })

    # 3. PyTorch MLP sweep
    X_tr_t = torch.from_numpy(X_train).float()
    y_tr_t = torch.from_numpy(y_train_multi).long()
    X_va_t = torch.from_numpy(X_val).float()
    y_va_t = torch.from_numpy(y_val_multi).long()
    for alpha in ALPHAS:
        out_dir = base_out / "mlp" / f"alpha_{alpha}"
        if (out_dir / "metrics.json").is_file():
            print(f"[SKIP] {out_dir} exists")
            val_m = json.loads((out_dir / "metrics.json").read_text())["validation"]
        else:
            print(f"[RUN] MLP alpha={alpha}")
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            wmap = compute_alpha_class_weights(y_train_multi, num_classes=num_classes, alpha=alpha)
            w_tensor = torch.tensor([wmap[i] for i in range(num_classes)], dtype=torch.float32)
            criterion = nn.CrossEntropyLoss(weight=w_tensor) if alpha > 0.0 else nn.CrossEntropyLoss()

            train_ds = TensorDataset(X_tr_t, y_tr_t)
            train_dl = TorchDataLoader(train_ds, batch_size=512, shuffle=True, num_workers=0)
            model = MLP(input_dim=39, hidden1=64, hidden2=32, output_dim=num_classes, dropout=0.2)
            opt = optim.Adam(model.parameters(), lr=0.001)

            best_state = None
            best_val_loss = float("inf")
            no_imp = 0
            t0 = time.time()
            for _epoch in range(10):
                model.train()
                for xb, yb in train_dl:
                    opt.zero_grad()
                    loss = criterion(model(xb), yb)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    vloss = criterion(model(X_va_t), y_va_t).item()
                if vloss < best_val_loss:
                    best_val_loss = vloss
                    best_state = copy.deepcopy(model.state_dict())
                    no_imp = 0
                else:
                    no_imp += 1
                if no_imp >= 3:
                    break
            tr_t = time.time() - t0
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            t1 = time.time()
            proba_parts = []
            with torch.no_grad():
                for start in range(0, X_va_t.shape[0], 100_000):
                    logits = model(X_va_t[start : start + 100_000])
                    proba_parts.append(torch.nn.functional.softmax(logits, dim=1).cpu().numpy())
            y_proba = np.vstack(proba_parts)
            y_pred = np.argmax(y_proba, axis=1)
            ev_t = time.time() - t1
            val_m = _save_run_artifacts(
                out_dir, "mlp", alpha, loader, train_meta, X_train, X_val, y_val_multi, y_val_bin,
                graph_id_val, edge_id_val, y_pred, y_proba, tr_t, ev_t, train_hash,
                {"seed": seed, "hidden1": 64, "hidden2": 32, "dropout": 0.2, "batch_size": 512, "max_epochs": 10, "patience": 3, "lr": 0.001, "weight_alpha": alpha},
            )
            torch.save(model.state_dict(), out_dir / "model.pt")
        summary_rows.append({
            "model": "PyTorch MLP", "alpha": alpha, "train_hash": train_hash[:12],
            "accuracy": val_m["accuracy"], "macro_f1": val_m["macro_f1"], "weighted_f1": val_m["weighted_f1"],
            "binary_precision": val_m["binary_precision"], "binary_recall": val_m["binary_recall"],
            "binary_f1": val_m["binary_f1"], "binary_average_precision": val_m["binary_average_precision"],
        })

    csv_path = base_out / "weighting_sweep_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    (base_out / "weighting_sweep_summary.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    print("[INFO] Weighting sweep complete. Summary:", csv_path)


if __name__ == "__main__":
    main()
