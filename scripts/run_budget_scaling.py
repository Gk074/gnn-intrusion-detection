"""Phase 5: Training-budget scaling study (100K vs 300K vs 500K) on validation.

Runs the validation-selected improved Part 2 configurations (RF alpha=0.5,
XGBoost alpha=0.5, MLP alpha=0.25) on Shiyi's corrected CICIDS-2018 episode
split at specified training budgets, strictly evaluating ONLY on validation.
Each run executes in an isolated subprocess so wall-clock duration and
OS PeakWorkingSetSize (MB) are measured accurately without cross-run leakage.
"""

from __future__ import annotations

import argparse
import ctypes
from ctypes import wintypes
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List


ROOT = Path(__file__).resolve().parents[1]

SELECTED_CONFIGS: List[Dict[str, Any]] = [
    {
        "model": "rf",
        "alpha": 0.5,
        "module": "src.baselines.train_rf",
        "extra_args": [
            "--n_estimators",
            "50",
            "--max_depth",
            "15",
            "--min_samples_leaf",
            "2",
        ],
        "baseline_100k_dir": ROOT / "results" / "improvement_study" / "weighting_sweep" / "rf" / "alpha_0.5",
    },
    {
        "model": "xgb",
        "alpha": 0.5,
        "module": "src.baselines.train_xgb",
        "extra_args": [
            "--n_estimators",
            "50",
            "--max_depth",
            "6",
            "--learning_rate",
            "0.1",
        ],
        "baseline_100k_dir": ROOT / "results" / "improvement_study" / "weighting_sweep" / "xgb" / "alpha_0.5",
    },
    {
        "model": "mlp",
        "alpha": 0.25,
        "module": "src.baselines.train_mlp",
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
        "baseline_100k_dir": ROOT / "results" / "improvement_study" / "weighting_sweep" / "mlp" / "alpha_0.25",
    },
]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.POINTER(ctypes.c_ulong)),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def _descendant_pids(root_pid: int) -> List[int]:
    """Return root_pid plus all currently alive descendant PIDs on Windows."""
    TH32CS_SNAPPROCESS = 0x00000002
    kernel32 = ctypes.windll.kernel32
    snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
    if snap == wintypes.HANDLE(-1).value:
        return [root_pid]
    children_map: Dict[int, List[int]] = {}
    try:
        entry = _PROCESSENTRY32W()
        entry.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
        if kernel32.Process32FirstW(snap, ctypes.byref(entry)):
            while True:
                children_map.setdefault(int(entry.th32ParentProcessID), []).append(
                    int(entry.th32ProcessID)
                )
                if not kernel32.Process32NextW(snap, ctypes.byref(entry)):
                    break
    finally:
        kernel32.CloseHandle(snap)

    pids = []
    stack = [root_pid]
    seen = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        pids.append(cur)
        stack.extend(children_map.get(cur, []))
    return pids


def _get_tree_working_set_mb(pid: int) -> float | None:
    """Return total current WorkingSetSize (MiB) across pid and descendants."""
    if sys.platform != "win32":
        return None
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    PROCESS_VM_READ = 0x0010
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    total_bytes = 0
    found = False
    for target_pid in _descendant_pids(pid):
        handle = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ, False, target_pid
        )
        if not handle:
            continue
        try:
            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                total_bytes += int(counters.WorkingSetSize)
                found = True
        finally:
            kernel32.CloseHandle(handle)
    return (total_bytes / (1024.0 * 1024.0)) if found else None


def _extract_val_summary(
    metrics_path: Path,
    model: str,
    alpha: float,
    budget: int,
    seed: int,
    wall_time_sec: float | None,
    peak_rss_mb: float | None,
    run_dir: Path,
) -> Dict[str, Any]:
    with open(metrics_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    val = payload["validation"]
    return {
        "model": model,
        "weight_alpha": alpha,
        "budget": budget,
        "seed": seed,
        "accuracy": float(val["accuracy"]),
        "macro_precision": float(val["macro_precision"]),
        "macro_recall": float(val["macro_recall"]),
        "macro_f1": float(val["macro_f1"]),
        "weighted_f1": float(val["weighted_f1"]),
        "binary_precision": float(val["binary_precision"]),
        "binary_recall": float(val["binary_recall"]),
        "binary_f1": float(val["binary_f1"]),
        "binary_average_precision": float(val["binary_average_precision"]),
        "train_time_seconds": float(payload.get("train_time_seconds", 0.0)),
        "eval_time_seconds_val": float(payload.get("eval_time_seconds_val", 0.0)),
        "wall_time_seconds": float(wall_time_sec) if wall_time_sec is not None else None,
        "peak_rss_mb": round(float(peak_rss_mb), 2) if peak_rss_mb is not None else None,
        "artifact_dir": str(run_dir.relative_to(ROOT)),
    }


def _run_subprocess(cmd: List[str], env: Dict[str, str]) -> tuple[int, float, float | None]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=str(ROOT), env=env)
    peak_mb: float | None = None
    while True:
        ret = proc.poll()
        sampled = _get_tree_working_set_mb(proc.pid)
        if sampled is not None:
            peak_mb = max(peak_mb or 0.0, sampled)
        if ret is not None:
            break
        time.sleep(0.5)
    wall = time.perf_counter() - t0
    return int(ret), wall, peak_mb


def run_scaling(budgets: List[int], seed: int, out_root: Path, force: bool = False) -> List[Dict[str, Any]]:
    out_root.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []

    env = os.environ.copy()
    mpl_dir = ROOT / "results" / ".mplconfig"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl_dir)

    # Include verified 100K Phase 4 baseline rows for unified budget curve comparison.
    for cfg in SELECTED_CONFIGS:
        m_path = cfg["baseline_100k_dir"] / "metrics.json"
        if m_path.exists():
            rows.append(
                _extract_val_summary(
                    m_path,
                    model=cfg["model"],
                    alpha=cfg["alpha"],
                    budget=100000,
                    seed=seed,
                    wall_time_sec=None,
                    peak_rss_mb=None,
                    run_dir=cfg["baseline_100k_dir"],
                )
            )

    for budget in budgets:
        budget_label = f"{budget // 1000}k"
        for cfg in SELECTED_CONFIGS:
            model = cfg["model"]
            alpha = cfg["alpha"]
            run_dir = out_root / f"{model}_{budget_label}_alpha_{alpha}_seed_{seed}"
            metrics_path = run_dir / "metrics.json"
            bench_path = run_dir / "resource_benchmark.json"

            if metrics_path.exists() and bench_path.exists() and not force:
                print(f"[SKIP] {model} alpha={alpha} budget={budget}: already complete at {run_dir}")
                with open(bench_path, "r", encoding="utf-8") as fh:
                    bench = json.load(fh)
                rows.append(
                    _extract_val_summary(
                        metrics_path,
                        model=model,
                        alpha=alpha,
                        budget=budget,
                        seed=seed,
                        wall_time_sec=bench.get("wall_time_seconds"),
                        peak_rss_mb=bench.get("peak_rss_mb"),
                        run_dir=run_dir,
                    )
                )
                continue

            run_dir.mkdir(parents=True, exist_ok=True)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                cfg["module"],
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
                str(run_dir),
                *cfg["extra_args"],
            ]
            print(f"[RUN] model={model} alpha={alpha} budget={budget} -> {run_dir}")
            rc, wall, peak_mb = _run_subprocess(cmd, env)
            if rc != 0:
                raise RuntimeError(f"Training failed (rc={rc}) for {model} budget={budget}")
            with open(bench_path, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "model": model,
                        "weight_alpha": alpha,
                        "budget": budget,
                        "seed": seed,
                        "wall_time_seconds": wall,
                        "peak_rss_mb": peak_mb,
                    },
                    fh,
                    indent=2,
                )
            rows.append(
                _extract_val_summary(
                    metrics_path,
                    model=model,
                    alpha=alpha,
                    budget=budget,
                    seed=seed,
                    wall_time_sec=wall,
                    peak_rss_mb=peak_mb,
                    run_dir=run_dir,
                )
            )
            print(
                f"[DONE] {model} {budget_label}: "
                f"val Macro F1={rows[-1]['macro_f1']:.4f}, "
                f"Bin F1={rows[-1]['binary_f1']:.4f}, "
                f"AP={rows[-1]['binary_average_precision']:.4f}, "
                f"wall={wall:.1f}s, peak_rss={peak_mb:.1f}MB"
            )

    rows.sort(key=lambda r: (r["model"], r["budget"]))
    csv_path = out_root / "budget_scaling_summary.csv"
    json_path = out_root / "budget_scaling_summary.json"
    if rows:
        fieldnames = list(rows[0].keys())
        with open(csv_path, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)
    print(f"Saved budget scaling summary to {csv_path}")
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Phase 5 training-budget scaling on CICIDS episode val split.")
    parser.add_argument("--budgets", type=int, nargs="+", default=[300000, 500000])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "results" / "improvement_study" / "budget_scaling",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_scaling(args.budgets, args.seed, args.output_root, force=args.force)


if __name__ == "__main__":
    main()
