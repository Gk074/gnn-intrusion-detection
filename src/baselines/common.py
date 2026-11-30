"""Common utilities shared across baseline training and evaluation scripts.

Provides configurable dataset-to-directory resolution for both UNSW-NB15 and the
corrected episode-aware CIC-IDS2018 split (``graphs_cicids_episode`` /
``features_cicids_episode``) without modifying UNSW behavior or falling back to
the obsolete chronological CICIDS split.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np


def compute_alpha_class_weights(
    y: np.ndarray,
    num_classes: int,
    alpha: float = 1.0,
) -> Dict[int, float]:
    """Compute tempered inverse-frequency class weights ``(N / (K * count_c)) ** alpha``.

    Classes not present in ``y`` receive neutral weight ``1.0``.
    """
    if alpha < 0.0:
        raise ValueError(f"alpha must be non-negative, got {alpha}")
    n_total = int(y.shape[0])
    present, counts = np.unique(y, return_counts=True)
    k_present = int(len(present))
    weights: Dict[int, float] = {cid: 1.0 for cid in range(num_classes)}
    if n_total == 0 or k_present == 0 or alpha == 0.0:
        return weights
    for cid, cnt in zip(present, counts):
        weights[int(cid)] = float((n_total / (k_present * int(cnt))) ** alpha)
    return weights


def compute_sample_weights_from_alpha(
    y: np.ndarray,
    num_classes: int,
    alpha: float = 1.0,
) -> np.ndarray:
    """Return per-sample ``float32`` weights derived from ``compute_alpha_class_weights``."""
    weight_map = compute_alpha_class_weights(y, num_classes=num_classes, alpha=alpha)
    return np.asarray([weight_map[int(lbl)] for lbl in y], dtype=np.float32)


def normalize_dataset_name(dataset: str) -> str:
    """Normalize user-facing dataset CLI names to ``'unsw'`` or ``'cicids'``."""
    normalized = dataset.strip().lower()
    if normalized == "unsw":
        return "unsw"
    if normalized in {"cicids", "cicids_episode"}:
        return "cicids"
    raise ValueError(
        f"Unsupported dataset: {dataset!r}. Choose 'unsw', 'cicids', or 'cicids_episode'."
    )


def resolve_split_name(dataset: str) -> str:
    """Return the graph sub-directory name for ``dataset``."""
    normalized = normalize_dataset_name(dataset)
    if normalized == "unsw":
        return "graphs_unsw"
    return "graphs_cicids_episode"


def resolve_feature_dir_name(dataset: str) -> str:
    """Return the feature/scaler sub-directory name for ``dataset``."""
    normalized = normalize_dataset_name(dataset)
    if normalized == "unsw":
        return "features"
    return "features_cicids_episode"


def resolve_default_data_root(dataset: str, repo_root: Path | None = None) -> Path:
    """Resolve the default data root for ``dataset`` when ``--data-root`` is omitted."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    normalized = normalize_dataset_name(dataset)
    if normalized == "cicids":
        return root / "data"
    if (root / "data" / "graphs_unsw").is_dir():
        return root / "data"
    return root / "graph_data_bundle" / "data"


def resolve_data_root_for_split(split_name: str, repo_root: Path | None = None) -> Path:
    """Resolve the default data root for an explicit graph ``split_name``."""
    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[2]
    if split_name == "graphs_cicids_episode":
        return root / "data"
    if (root / "data" / split_name).is_dir():
        return root / "data"
    return root / "graph_data_bundle" / "data"


__all__ = [
    "normalize_dataset_name",
    "resolve_split_name",
    "resolve_feature_dir_name",
    "resolve_default_data_root",
    "resolve_data_root_for_split",
    "compute_alpha_class_weights",
    "compute_sample_weights_from_alpha",
]
