"""Data integrity and cross-partition leakage audit for the corrected CICIDS episode split."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Set

import joblib
import numpy as np

from src.baselines.data_loader import DataLoader


def _row_hashes(arr: np.ndarray) -> np.ndarray:
    """Hash each row of a 2D float32 array to a 64-bit integer digest."""
    c = np.ascontiguousarray(arr, dtype=np.float32)
    # Use pandas/numpy byte-level blake2b via void view for deterministic exact match
    row_bytes = c.view(np.dtype((np.void, c.shape[1] * c.dtype.itemsize))).ravel()
    # Map unique bytes via hashlib.blake2b on unique rows per chunk for speed
    out = np.empty(c.shape[0], dtype=np.uint64)
    for i in range(c.shape[0]):
        out[i] = int.from_bytes(hashlib.blake2b(row_bytes[i].tobytes(), digest_size=8).digest(), "little")
    return out


def _fast_split_row_hashes(graph_files: List[Path], benign_id: int) -> tuple[Set[bytes], Set[bytes], int, int]:
    """Return unique exact feature-row byte keys and (feature+label) byte keys across graphs."""
    feat_keys: Set[bytes] = set()
    feat_lbl_keys: Set[bytes] = set()
    total_rows = 0
    mismatch_count = 0

    for gpath in graph_files:
        with np.load(gpath, allow_pickle=False) as d:
            X = np.ascontiguousarray(d["edge_attr"], dtype=np.float32)
            y_att = np.asarray(d["edge_attack"], dtype=np.int64)
            y_bin = np.asarray(d["edge_label"], dtype=np.int64)
        total_rows += int(X.shape[0])
        if not np.array_equal((y_att != benign_id).astype(np.int64), y_bin):
            mismatch_count += 1

        # Unique rows within this graph first (very fast in C via np.unique on void view)
        void_view = X.view(np.dtype((np.void, X.shape[1] * X.dtype.itemsize))).ravel()
        uniq_rows, idx = np.unique(void_view, return_index=True)
        for u in uniq_rows:
            feat_keys.add(hashlib.blake2b(u.tobytes(), digest_size=12).digest())

        # Combine feature + label as structured array for exact (X, y) uniqueness check
        combined = np.empty(
            X.shape[0],
            dtype=[("x", np.void, X.shape[1] * 4), ("y", np.int32)],
        )
        combined["x"] = void_view
        combined["y"] = y_att.astype(np.int32)
        for cu in np.unique(combined):
            feat_lbl_keys.add(hashlib.blake2b(cu.tobytes(), digest_size=12).digest())

    return feat_keys, feat_lbl_keys, total_rows, mismatch_count


def run_integrity_audit() -> Dict[str, Any]:
    graph_dir = Path("data/graphs_cicids_episode")
    feat_dir = Path("data/features_cicids_episode")
    unsw_feat_dir = Path("graph_data_bundle/data/features")

    # 1. File overlap across splits
    splits = {
        s: sorted(graph_dir.glob(f"{s}_graph_*.npz")) for s in ("train", "val", "test")
    }
    split_names = {s: {p.name for p in files} for s, files in splits.items()}
    file_hashes = {
        s: {hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
        for s, files in splits.items()
    }
    filename_overlap = {
        "train_val": len(split_names["train"] & split_names["val"]),
        "train_test": len(split_names["train"] & split_names["test"]),
        "val_test": len(split_names["val"] & split_names["test"]),
    }
    file_content_overlap = {
        "train_val": len(file_hashes["train"] & file_hashes["val"]),
        "train_test": len(file_hashes["train"] & file_hashes["test"]),
        "val_test": len(file_hashes["val"] & file_hashes["test"]),
    }

    # 2. Feature names, scaler & label mapping checks
    cic_fnames = list(joblib.load(feat_dir / "feature_names.joblib"))
    unsw_fnames = list(joblib.load(unsw_feat_dir / "feature_names.joblib"))
    scaler = joblib.load(feat_dir / "scaler.joblib")
    class_names = json.loads((graph_dir / "class_names.json").read_text(encoding="utf-8"))
    benign_id = class_names.index("Benign")

    forbidden_cols = {"label", "attack", "edge_attack", "edge_label", "ipv4_src_addr", "ipv4_dst_addr"}
    suspicious_cols = [c for c in cic_fnames if c.lower() in forbidden_cols]

    # Check train-only scaler against X_train.npy shape/stats
    x_train_npy = np.load(feat_dir / "X_train.npy", mmap_mode="r")
    x_val_npy = np.load(feat_dir / "X_val.npy", mmap_mode="r")
    x_test_npy = np.load(feat_dir / "X_test.npy", mmap_mode="r")
    # Sample 100k rows from X_train.npy and X_val.npy to confirm train-fitted scale
    train_sample_mean = float(np.mean(x_train_npy[:100_000]))
    train_sample_std = float(np.std(x_train_npy[:100_000]))

    # 3. Exact duplicate flow records across splits (using edge_attr + edge_attack hashes)
    print("[INFO] Hashing flow records across train/val/test graphs...")
    tr_f, tr_fl, tr_n, tr_mm = _fast_split_row_hashes(splits["train"], benign_id)
    va_f, va_fl, va_n, va_mm = _fast_split_row_hashes(splits["val"], benign_id)
    te_f, te_fl, te_n, te_mm = _fast_split_row_hashes(splits["test"], benign_id)

    exact_feature_overlap = {
        "unique_train_feature_rows": len(tr_f),
        "unique_val_feature_rows": len(va_f),
        "unique_test_feature_rows": len(te_f),
        "train_val_shared_unique_feature_rows": len(tr_f & va_f),
        "train_test_shared_unique_feature_rows": len(tr_f & te_f),
        "val_test_shared_unique_feature_rows": len(va_f & te_f),
    }
    exact_feature_label_overlap = {
        "train_val_shared_unique_feature_label_rows": len(tr_fl & va_fl),
        "train_test_shared_unique_feature_label_rows": len(tr_fl & te_fl),
        "val_test_shared_unique_feature_label_rows": len(va_fl & te_fl),
    }

    # 4. DataLoader duplicate & sampling check
    loader = DataLoader(data_root=Path("data"), split_name="graphs_cicids_episode", seed=42)
    X_100k_a, y_100k_a, meta_a = loader.load_training(max_samples=100_000)
    X_100k_b, y_100k_b, _ = loader.load_training(max_samples=100_000)
    deterministic_sampling = bool(np.array_equal(X_100k_a, X_100k_b) and np.array_equal(y_100k_a, y_100k_b))

    _, _, _, val_gids, val_eids = loader.load_split_with_ids("val")
    stride = int(np.max(val_eids)) + 1
    val_unique_pairs = int(np.unique(val_gids * stride + val_eids).size)

    report = {
        "graph_counts": {s: len(files) for s, files in splits.items()},
        "flow_counts": {"train": tr_n, "val": va_n, "test": te_n},
        "binary_label_mismatch_graphs": {"train": tr_mm, "val": va_mm, "test": te_mm},
        "filename_overlap": filename_overlap,
        "file_sha256_overlap": file_content_overlap,
        "feature_count": len(cic_fnames),
        "feature_names": cic_fnames,
        "feature_names_match_unsw": cic_fnames == unsw_fnames,
        "suspicious_label_or_id_columns": suspicious_cols,
        "class_names": class_names,
        "benign_id": benign_id,
        "scaler_check": {
            "type": type(scaler).__name__,
            "n_features_in": int(scaler.n_features_in_),
            "n_samples_seen": float(scaler.n_samples_seen_),
            "X_train_npy_shape": list(x_train_npy.shape),
            "X_val_npy_shape": list(x_val_npy.shape),
            "X_test_npy_shape": list(x_test_npy.shape),
            "scaler_matches_X_train_npy_count": float(scaler.n_samples_seen_) == float(x_train_npy.shape[0]),
            "X_train_first100k_mean": train_sample_mean,
            "X_train_first100k_std": train_sample_std,
        },
        "exact_feature_overlap": exact_feature_overlap,
        "exact_feature_label_overlap": exact_feature_label_overlap,
        "loader_checks": {
            "deterministic_100k_sampling": deterministic_sampling,
            "samples_collected": int(X_100k_a.shape[0]),
            "val_total_rows": int(len(val_gids)),
            "val_unique_graph_edge_pairs": val_unique_pairs,
            "val_duplicate_pairs": int(len(val_gids) - val_unique_pairs),
        },
    }

    out_path = Path("results/improvement_study/data_integrity_leakage_audit.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[INFO] Integrity & leakage audit saved to {out_path}")
    return report


if __name__ == "__main__":
    run_integrity_audit()
