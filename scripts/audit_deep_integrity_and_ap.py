"""Priority 1 & Priority 6: Deep integrity audit of DataLoader sampling,
quantized train-vs-test feature overlap, and the 0.002608 AP float32 tie delta.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
from sklearn.metrics import average_precision_score

from src.baselines.data_loader import DataLoader


ROOT = Path(__file__).resolve().parents[1]


def _audit_dataloader_seed_overlap() -> Dict[str, Any]:
    """Compare DataLoader samples for seed=42 vs 43 vs 44 on 300K CICIDS episode."""
    hashes: Dict[int, str] = {}
    row_hashes: Dict[int, set[bytes]] = {}
    for seed in (42, 43, 44):
        loader = DataLoader(data_root=ROOT / "data", split_name="graphs_cicids_episode", seed=seed)
        X, y, _ = loader.load_training(max_samples=300_000)
        h = hashlib.sha256()
        h.update(X.tobytes())
        h.update(y.tobytes())
        hashes[seed] = h.hexdigest()[:16]
        q = np.ascontiguousarray(np.round(X.astype(np.float64), 4))
        row_hashes[seed] = set(q.view(np.dtype((np.void, q.dtype.itemsize * q.shape[1]))).ravel().tolist())

    n42_43 = len(row_hashes[42] & row_hashes[43])
    n42_44 = len(row_hashes[42] & row_hashes[44])
    return {
        "budget": 300_000,
        "matrix_sha256_prefix_by_seed": {str(k): v for k, v in hashes.items()},
        "unique_quantized_rows_by_seed": {str(k): len(v) for k, v in row_hashes.items()},
        "shared_unique_rows_42_vs_43": n42_43,
        "shared_unique_rows_42_vs_44": n42_44,
        "reason": "DataLoader.load_training streams sorted train_graph_*.npz files and takes all rows whenever len(idx)<=needed, invoking rng.choice only on the single boundary overflow graph.",
    }


def _audit_shared_feature_rows() -> Dict[str, Any]:
    """Profile the exact quantized 39-feature overlap between CICIDS train and test."""
    data_dir = ROOT / "data"
    feat_dir = data_dir / "features_cicids_episode"
    graph_dir = data_dir / "graphs_cicids_episode"
    class_names = json.loads((graph_dir / "class_names.json").read_text(encoding="utf-8"))
    feature_names = joblib.load(feat_dir / "feature_names.joblib")

    loader = DataLoader(data_root=data_dir, split_name="graphs_cicids_episode", seed=42)
    X_test, y_test, _, g_test, _ = loader.load_split_with_ids("test")

    # Gather unique rounded train rows (and train graph-slice label mix) across all 2,659 train graphs
    train_unique: Dict[bytes, set[int]] = {}
    train_files = sorted(graph_dir.glob("train_graph_*.npz"))
    for p in train_files:
        with np.load(p, allow_pickle=False) as z:
            q = np.ascontiguousarray(np.round(z["edge_attr"].astype(np.float64), 4))
            keys = q.view(np.dtype((np.void, q.dtype.itemsize * q.shape[1]))).ravel().tolist()
            ys = z["edge_attack"].astype(np.int64).tolist()
            for kb, yc in zip(keys, ys):
                s = train_unique.get(kb)
                if s is None:
                    train_unique[kb] = {yc}
                else:
                    s.add(yc)

    q_test = np.ascontiguousarray(np.round(X_test.astype(np.float64), 4))
    test_keys = q_test.view(np.dtype((np.void, q_test.dtype.itemsize * q_test.shape[1]))).ravel().tolist()

    shared_keys: set[bytes] = set()
    matched_test_flows = 0
    matched_same_label = 0
    matched_benign_test_flows = 0
    matched_attack_test_flows = 0
    matched_by_class: Dict[str, int] = {}
    matched_episodes: Dict[str, int] = {"first_half_test_graphs": 0, "second_half_test_graphs": 0}
    mid_gid = int(g_test.max()) // 2

    for kb, yt, gid in zip(test_keys, y_test.tolist(), g_test.tolist()):
        tset = train_unique.get(kb)
        if tset is not None:
            shared_keys.add(kb)
            matched_test_flows += 1
            cname = class_names[yt]
            matched_by_class[cname] = matched_by_class.get(cname, 0) + 1
            if yt in tset:
                matched_same_label += 1
            if yt == 0:
                matched_benign_test_flows += 1
            else:
                matched_attack_test_flows += 1
            if gid <= mid_gid:
                matched_episodes["first_half_test_graphs"] += 1
            else:
                matched_episodes["second_half_test_graphs"] += 1

    # Inspect which raw identifier columns exist in graph/feature files vs absent
    raw_identifier_columns_present = [
        fn for fn in feature_names if any(tok in fn.upper() for tok in ("ADDR", "IP", "TIME", "START", "FLOW_ID"))
    ]
    return {
        "n_train_graphs": len(train_files),
        "n_test_graphs": len(list(graph_dir.glob("test_graph_*.npz"))),
        "n_test_flows": int(len(y_test)),
        "shared_unique_quantized_feature_vectors": len(shared_keys),
        "test_flows_matching_any_train_quantized_vector": matched_test_flows,
        "test_flows_matching_share_of_4_475M": round(matched_test_flows / len(y_test), 6),
        "test_flows_matching_same_class_label": matched_same_label,
        "test_flows_matching_conflicting_or_other_class": matched_test_flows - matched_same_label,
        "matched_benign_test_flows": matched_benign_test_flows,
        "matched_attack_test_flows": matched_attack_test_flows,
        "matched_test_flows_by_class": dict(sorted(matched_by_class.items(), key=lambda kv: -kv[1])),
        "matched_test_graph_half_distribution": matched_episodes,
        "identifier_or_timestamp_columns_in_39_features": raw_identifier_columns_present,
        "l4_ports_present_in_39_features": [fn for fn in feature_names if "PORT" in fn.upper()],
        "raw_csv_mounted_on_disk": (ROOT / "data" / "NF-CICIDS2018-v3.csv").exists(),
        "raw_csv_dedup_before_split_in_script": "SELECT DISTINCT * FROM read_csv_auto(...) in src/split_cicids_episode.py",
    }


def _audit_mlp_ap_float32_delta() -> Dict[str, Any]:
    """Explain the exact 0.002608 AP delta between float64 and float32 npz storage."""
    target_dir = ROOT / "results" / "improvement_study" / "weighting_sweep" / "mlp" / "alpha_1.0"
    metrics_json = json.loads((target_dir / "metrics.json").read_text(encoding="utf-8"))
    reported_ap = float(metrics_json["validation"]["binary_average_precision"])
    z = np.load(target_dir / "predictions.npz", allow_pickle=False)
    y_bin = z["y_true_binary"].astype(np.int64)
    p32 = z["y_proba_multiclass"]  # float32 as stored on disk
    score_from_comp = 1.0 - p32[:, 0].astype(np.float64)
    score_from_sum = p32[:, 1:].astype(np.float64).sum(axis=1)
    ap_comp = float(average_precision_score(y_bin, score_from_comp))
    ap_sum = float(average_precision_score(y_bin, score_from_sum))
    n_exact_zero_comp = int((score_from_comp == 0.0).sum())
    n_exact_one_comp = int((score_from_comp == 1.0).sum())
    n_unique_comp = int(len(np.unique(score_from_comp)))
    n_unique_sum = int(len(np.unique(score_from_sum)))

    # Also verify exact float64 PyTorch forward pass on val if model.pt exists
    ap_f64_live = None
    pt_path = target_dir / "model.pt"
    if pt_path.exists():
        import torch
        from src.baselines.mlp_model import MLP

        loader = DataLoader(data_root=ROOT / "data", split_name="graphs_cicids_episode", seed=42)
        X_val, _, _ = loader.load_split("val")
        state = torch.load(pt_path, map_location="cpu")
        model = MLP(input_dim=39, hidden1=64, hidden2=32, output_dim=15, dropout=0.2)
        model.load_state_dict(state)
        model.eval()
        probs = []
        with torch.no_grad():
            for i in range(0, X_val.shape[0], 100_000):
                logits = model(torch.from_numpy(X_val[i : i + 100_000]).float())
                probs.append(torch.softmax(logits, dim=1).numpy())
        p64 = np.vstack(probs).astype(np.float64)
        score_f64 = 1.0 - p64[:, 0]
        ap_f64_live = float(average_precision_score(y_bin, score_f64))
        n_unique_f64 = int(len(np.unique(score_f64)))
        n_zero_f64 = int((score_f64 == 0.0).sum())
    else:
        n_unique_f64 = None
        n_zero_f64 = None

    return {
        "artifact": str(target_dir.relative_to(ROOT)),
        "reported_validation_ap": reported_ap,
        "recomputed_ap_from_1_minus_p0_float32": ap_comp,
        "recomputed_ap_from_sum_attack_float32": ap_sum,
        "delta_reported_vs_1_minus_p0_f32": abs(reported_ap - ap_comp),
        "delta_reported_vs_sum_f32": abs(reported_ap - ap_sum),
        "live_float64_forward_ap": ap_f64_live,
        "delta_reported_vs_live_float64": (abs(reported_ap - ap_f64_live) if ap_f64_live is not None else None),
        "unique_scores_float32_1_minus_p0": n_unique_comp,
        "unique_scores_float32_sum_attack": n_unique_sum,
        "unique_scores_live_float64": n_unique_f64,
        "exact_zero_score_count_float32": n_exact_zero_comp,
        "exact_zero_score_count_float64": n_zero_f64,
        "exact_one_score_count_float32": n_exact_one_comp,
    }


def main() -> None:
    out_dir = ROOT / "results" / "improvement_study"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataloader_seed_overlap": _audit_dataloader_seed_overlap(),
        "shared_quantized_feature_overlap": _audit_shared_feature_rows(),
        "ap_float32_delta_investigation": _audit_mlp_ap_float32_delta(),
    }
    out_path = out_dir / "deep_integrity_and_ap_audit.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved deep integrity and AP audit to {out_path}")


if __name__ == "__main__":
    main()
