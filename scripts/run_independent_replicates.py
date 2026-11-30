"""Priority 1: Genuine independent-sampling 3-seed replicates across all 2,659 CICIDS train graphs.

Unlike DataLoader.load_training() (which streams graphs in sorted order and leaves
seed unwired by default), this script draws true per-class uniform random subsamples
across all 13,295,000 training flows for seeds 42, 43, 44, records (graph_idx, edge_idx)
and SHA-256 sample hashes, and trains RF (alpha=0.5, 500K), XGBoost (alpha=0.5, 300K),
and PyTorch MLP (alpha=0.25, 300K) with distinct data + model seeds.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import torch
import torch.nn as nn
from torch.utils.data import DataLoader as TorchDataLoader, TensorDataset
import xgboost as xgb

from src.baselines.common import compute_alpha_class_weights, compute_sample_weights_from_alpha
from src.baselines.data_loader import DataLoader
from src.baselines.eval_utils import XGBModelWrapper, align_probabilities, save_predictions_npz
from src.baselines.mlp_model import MLP
from src.eval.metrics import compute_metrics, compute_proba_metrics


ROOT = Path(__file__).resolve().parents[1]


def _draw_global_stratified_sample(
    train_files: List[Path],
    class_counts: Dict[int, int],
    max_samples: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Uniformly sample max_samples rows per class across ALL train_files without replacement."""
    helper = DataLoader(data_root=ROOT / "data", split_name="graphs_cicids_episode", seed=seed)
    targets = helper._determine_sampling_targets(class_counts, max_samples)
    rng = np.random.RandomState(seed)

    # Generate sorted global class-local positions to keep across all train_files
    chosen_sorted: Dict[int, np.ndarray] = {}
    ptr: Dict[int, int] = {cid: 0 for cid in class_counts}
    seen: Dict[int, int] = {cid: 0 for cid in class_counts}
    for cid, total_c in sorted(class_counts.items()):
        t = targets[cid]
        if t >= total_c:
            chosen_sorted[cid] = np.arange(total_c, dtype=np.int64)
        elif t <= 0:
            chosen_sorted[cid] = np.empty(0, dtype=np.int64)
        else:
            chosen_sorted[cid] = np.sort(rng.choice(total_c, size=t, replace=False).astype(np.int64))

    X_parts: List[np.ndarray] = []
    y_parts: List[np.ndarray] = []
    g_idx_parts: List[np.ndarray] = []
    e_idx_parts: List[np.ndarray] = []

    for g_idx, p in enumerate(train_files):
        with np.load(p, allow_pickle=False) as z:
            ea = z["edge_attr"]
            yc = z["edge_attack"].astype(np.int64)

        picked_local: List[np.ndarray] = []
        picked_y: List[np.ndarray] = []
        for cid in np.unique(yc):
            cid_i = int(cid)
            local_pos = np.where(yc == cid_i)[0]
            n_here = len(local_pos)
            start = seen[cid_i]
            end = start + n_here
            seen[cid_i] = end

            arr = chosen_sorted[cid_i]
            cur = ptr[cid_i]
            if cur >= len(arr):
                continue
            # Advance slice [cur : next_cur) falling in [start, end)
            hi = int(np.searchsorted(arr, end, side="left", sorter=None))
            if hi > cur:
                rel = arr[cur:hi] - start
                picked_local.append(local_pos[rel])
                picked_y.append(np.full(len(rel), cid_i, dtype=np.int64))
                ptr[cid_i] = hi

        if picked_local:
            sel_local = np.concatenate(picked_local)
            sel_y = np.concatenate(picked_y)
            X_parts.append(ea[sel_local])
            y_parts.append(sel_y)
            g_idx_parts.append(np.full(len(sel_local), g_idx, dtype=np.int32))
            e_idx_parts.append(sel_local.astype(np.int32))

    X = np.vstack(X_parts).astype(np.float32)
    y = np.concatenate(y_parts).astype(np.int64)
    g_ids = np.concatenate(g_idx_parts)
    e_ids = np.concatenate(e_idx_parts)

    # Shuffle order consistently with seed so minibatches are not graph-ordered
    perm = rng.permutation(len(y))
    return X[perm], y[perm], g_ids[perm], e_ids[perm]


def _matrix_sha256(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(X.tobytes())
    h.update(y.tobytes())
    return h.hexdigest()


def _eval_split(
    split_name: str,
    y_true: np.ndarray,
    y_bin_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    g_ids: np.ndarray,
    e_ids: np.ndarray,
    class_names: List[str],
    benign_id: int,
    out_dir: Path,
) -> Dict[str, Any]:
    y_bin_pred = (y_pred != benign_id).astype(np.int64)
    m = compute_metrics(
        y_true,
        y_pred,
        class_names=class_names,
        binary_true=y_bin_true,
        binary_pred=y_bin_pred,
        benign_id=benign_id,
    )
    pm = compute_proba_metrics(
        y_true,
        y_proba,
        class_names=class_names,
        benign_id=benign_id,
        binary_true=y_bin_true,
    )
    m["binary_average_precision"] = pm["binary_average_precision"]
    m["per_class_average_precision"] = pm["per_class_average_precision"]

    out_dir.mkdir(parents=True, exist_ok=True)
    save_predictions_npz(
        out_dir / "predictions.npz",
        y_true_multiclass=y_true,
        y_pred_multiclass=y_pred,
        y_true_binary=y_bin_true,
        y_pred_binary=y_bin_pred,
        y_proba_multiclass=y_proba,
        graph_id=g_ids,
        edge_id=e_ids,
        class_names=class_names,
        benign_class_id=benign_id,
        dataset="CICIDS",
        split=split_name,
    )
    return m


def _train_mlp_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    alpha: float,
    seed: int,
) -> MLP:
    torch.manual_seed(seed)
    np.random.seed(seed)
    weight_map = compute_alpha_class_weights(y_train, num_classes=num_classes, alpha=alpha)
    w_tensor = torch.tensor([weight_map[i] for i in range(num_classes)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=w_tensor)

    model = MLP(input_dim=X_train.shape[1], hidden1=64, hidden2=32, output_dim=num_classes, dropout=0.2)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ds = TensorDataset(torch.from_numpy(X_train).float(), torch.from_numpy(y_train).long())
    gen = torch.Generator().manual_seed(seed)
    dl = TorchDataLoader(ds, batch_size=512, shuffle=True, generator=gen)

    best_loss = float("inf")
    best_state = None
    no_improve = 0
    X_val_t = torch.from_numpy(X_val).float()
    y_val_t = torch.from_numpy(y_val).long()

    for _epoch in range(10):
        model.train()
        for xb, yb in dl:
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for i in range(0, X_val_t.shape[0], 100_000):
                logits = model(X_val_t[i : i + 100_000])
                val_losses.append(float(criterion(logits, y_val_t[i : i + 100_000]).item()) * len(logits))
        val_loss = sum(val_losses) / len(X_val_t)
        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 3:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _predict_mlp_batched(model: MLP, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    probs = []
    with torch.no_grad():
        for i in range(0, X.shape[0], 100_000):
            logits = model(torch.from_numpy(X[i : i + 100_000]).float())
            probs.append(torch.softmax(logits, dim=1).numpy())
    y_proba = np.vstack(probs)
    return np.argmax(y_proba, axis=1), y_proba


def main() -> None:
    out_root = ROOT / "results" / "improvement_study" / "independent_replicates"
    out_root.mkdir(parents=True, exist_ok=True)
    seeds = [42, 43, 44]

    loader = DataLoader(data_root=ROOT / "data", split_name="graphs_cicids_episode", seed=42)
    class_names = loader.class_names
    num_classes = len(class_names)
    benign_id = loader.benign_id
    train_files = loader._list_graph_files("train")
    class_counts = loader._count_training_classes()

    print("Loading validation and held-out test splits once...")
    X_val, y_val, y_val_bin, g_val, e_val = loader.load_split_with_ids("val")
    X_test, y_test, y_test_bin, g_test, e_test = loader.load_split_with_ids("test")

    sample_meta: Dict[int, Dict[int, Dict[str, Any]]] = {500_000: {}, 300_000: {}}
    sample_pairs_sets: Dict[int, Dict[int, set[tuple[int, int]]]] = {500_000: {}, 300_000: {}}
    run_rows: List[Dict[str, Any]] = []

    for seed in seeds:
        print(f"\n=== Seed {seed}: Independent Stratified Sampling ===")
        t0 = time.perf_counter()
        X_500k, y_500k, g500, e500 = _draw_global_stratified_sample(train_files, class_counts, 500_000, seed)
        X_300k, y_300k, g300, e300 = _draw_global_stratified_sample(train_files, class_counts, 300_000, seed + 1000)
        print(f"Sampled 500K + 300K in {time.perf_counter() - t0:.1f}s")

        for budget, X_b, y_b, g_b, e_b in (
            (500_000, X_500k, y_500k, g500, e500),
            (300_000, X_300k, y_300k, g300, e300),
        ):
            sha = _matrix_sha256(X_b, y_b)
            pairs = set(zip(g_b.tolist(), e_b.tolist()))
            sample_pairs_sets[budget][seed] = pairs
            np.savez_compressed(out_root / f"sample_{budget // 1000}k_seed_{seed}_indices.npz", graph_idx=g_b, edge_idx=e_b)
            sample_meta[budget][seed] = {
                "samples": int(len(y_b)),
                "sha256": sha,
                "unique_pairs": len(pairs),
            }

        # 1) RF (500K, alpha=0.5)
        rf_dir = out_root / "rf_500k_alpha_0.5" / f"seed_{seed}"
        sw_rf = compute_sample_weights_from_alpha(y_500k, num_classes=num_classes, alpha=0.5)
        rf = RandomForestClassifier(
            n_estimators=50, max_depth=15, min_samples_leaf=2, n_jobs=-1, random_state=seed
        )
        t_tr = time.perf_counter()
        rf.fit(X_500k, y_500k, sample_weight=sw_rf)
        print(f"[RF 500K seed={seed}] trained in {time.perf_counter() - t_tr:.1f}s")
        (rf_dir).mkdir(parents=True, exist_ok=True)
        joblib.dump(rf, rf_dir / "model.joblib")
        for s_name, Xs, ys, ysb, gs, es in (
            ("val", X_val, y_val, y_val_bin, g_val, e_val),
            ("test", X_test, y_test, y_test_bin, g_test, e_test),
        ):
            yp = rf.predict(Xs)
            ypr = align_probabilities(rf.predict_proba(Xs), rf.classes_, num_classes)
            m = _eval_split(s_name, ys, ysb, yp, ypr, gs, es, class_names, benign_id, rf_dir / f"{s_name}_eval")
            (rf_dir / f"{s_name}_eval" / "metrics.json").write_text(
                json.dumps({"evaluation" if s_name == "test" else "validation": m}, indent=2), encoding="utf-8"
            )
            run_rows.append(
                {
                    "model": "rf",
                    "budget": 500_000,
                    "alpha": 0.5,
                    "seed": seed,
                    "sample_sha256": sample_meta[500_000][seed]["sha256"][:16],
                    "split": s_name,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "binary_precision": m["binary_precision"],
                    "binary_recall": m["binary_recall"],
                    "binary_f1": m["binary_f1"],
                    "binary_average_precision": m["binary_average_precision"],
                }
            )

        # 2) XGBoost (300K, alpha=0.5)
        xgb_dir = out_root / "xgb_300k_alpha_0.5" / f"seed_{seed}"
        le = LabelEncoder()
        y_enc = le.fit_transform(y_300k)
        sw_xgb = compute_sample_weights_from_alpha(y_enc, num_classes=len(le.classes_), alpha=0.5)
        clf = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=len(le.classes_),
            n_estimators=50,
            max_depth=6,
            learning_rate=0.1,
            tree_method="hist",
            n_jobs=-1,
            seed=seed,
        )
        t_tr = time.perf_counter()
        clf.fit(X_300k, y_enc, sample_weight=sw_xgb)
        print(f"[XGB 300K seed={seed}] trained in {time.perf_counter() - t_tr:.1f}s")
        wrapper = XGBModelWrapper(clf, le, num_classes)
        xgb_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(wrapper, xgb_dir / "model.joblib")
        for s_name, Xs, ys, ysb, gs, es in (
            ("val", X_val, y_val, y_val_bin, g_val, e_val),
            ("test", X_test, y_test, y_test_bin, g_test, e_test),
        ):
            yp = wrapper.predict(Xs)
            ypr = wrapper.predict_proba(Xs)
            m = _eval_split(s_name, ys, ysb, yp, ypr, gs, es, class_names, benign_id, xgb_dir / f"{s_name}_eval")
            (xgb_dir / f"{s_name}_eval" / "metrics.json").write_text(
                json.dumps({"evaluation" if s_name == "test" else "validation": m}, indent=2), encoding="utf-8"
            )
            run_rows.append(
                {
                    "model": "xgb",
                    "budget": 300_000,
                    "alpha": 0.5,
                    "seed": seed,
                    "sample_sha256": sample_meta[300_000][seed]["sha256"][:16],
                    "split": s_name,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "binary_precision": m["binary_precision"],
                    "binary_recall": m["binary_recall"],
                    "binary_f1": m["binary_f1"],
                    "binary_average_precision": m["binary_average_precision"],
                }
            )

        # 3) MLP (300K, alpha=0.25)
        mlp_dir = out_root / "mlp_300k_alpha_0.25" / f"seed_{seed}"
        t_tr = time.perf_counter()
        mlp = _train_mlp_model(X_300k, y_300k, X_val, y_val, num_classes=num_classes, alpha=0.25, seed=seed)
        print(f"[MLP 300K seed={seed}] trained in {time.perf_counter() - t_tr:.1f}s")
        mlp_dir.mkdir(parents=True, exist_ok=True)
        torch.save(mlp.state_dict(), mlp_dir / "model.pt")
        for s_name, Xs, ys, ysb, gs, es in (
            ("val", X_val, y_val, y_val_bin, g_val, e_val),
            ("test", X_test, y_test, y_test_bin, g_test, e_test),
        ):
            yp, ypr = _predict_mlp_batched(mlp, Xs)
            m = _eval_split(s_name, ys, ysb, yp, ypr, gs, es, class_names, benign_id, mlp_dir / f"{s_name}_eval")
            (mlp_dir / f"{s_name}_eval" / "metrics.json").write_text(
                json.dumps({"evaluation" if s_name == "test" else "validation": m}, indent=2), encoding="utf-8"
            )
            run_rows.append(
                {
                    "model": "mlp",
                    "budget": 300_000,
                    "alpha": 0.25,
                    "seed": seed,
                    "sample_sha256": sample_meta[300_000][seed]["sha256"][:16],
                    "split": s_name,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "weighted_f1": m["weighted_f1"],
                    "binary_precision": m["binary_precision"],
                    "binary_recall": m["binary_recall"],
                    "binary_f1": m["binary_f1"],
                    "binary_average_precision": m["binary_average_precision"],
                }
            )

    overlap_stats = {}
    for b in (500_000, 300_000):
        overlap_stats[str(b)] = {
            "overlap_42_43": len(sample_pairs_sets[b][42] & sample_pairs_sets[b][43]),
            "overlap_42_44": len(sample_pairs_sets[b][42] & sample_pairs_sets[b][44]),
            "overlap_43_44": len(sample_pairs_sets[b][43] & sample_pairs_sets[b][44]),
            "pct_42_43": round(100.0 * len(sample_pairs_sets[b][42] & sample_pairs_sets[b][43]) / b, 2),
        }

    metric_keys = [
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "binary_precision",
        "binary_recall",
        "binary_f1",
        "binary_average_precision",
    ]
    summary_rows: List[Dict[str, Any]] = []
    for m_key in ("rf", "xgb", "mlp"):
        for s_name in ("val", "test"):
            sub = [r for r in run_rows if r["model"] == m_key and r["split"] == s_name]
            srow: Dict[str, Any] = {
                "model": m_key,
                "budget": sub[0]["budget"],
                "alpha": sub[0]["alpha"],
                "split": s_name,
                "n_replicates": len(sub),
            }
            for mk in metric_keys:
                vals = [r[mk] for r in sub]
                mu = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                srow[f"{mk}_mean"] = mu
                srow[f"{mk}_std"] = sd
                srow[f"{mk}_fmt"] = f"{mu:.4f} +/- {sd:.4f}"
            summary_rows.append(srow)

    with open(out_root / "independent_replicate_runs.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(run_rows[0].keys()))
        w.writeheader()
        w.writerows(run_rows)
    with open(out_root / "independent_replicate_summary.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    (out_root / "independent_replicate_summary.json").write_text(
        json.dumps(
            {
                "sample_meta": sample_meta,
                "pairwise_overlap": overlap_stats,
                "runs": run_rows,
                "summary": summary_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved genuine independent-sampling replicate results to {out_root}")


if __name__ == "__main__":
    main()
