"""Phase 8 & 9: Generate verified tables, figures, Markdown, LaTeX, and Windows export."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Sequence

# Configure writable cache before importing pyplot on sandboxed Windows environments.
ROOT = Path(__file__).resolve().parents[1]
MPL_DIR = ROOT / "results" / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CLASS_NAMES_FALLBACK = [
    "Benign",
    "Bot",
    "Brute_Force_-Web",
    "Brute_Force_-XSS",
    "DDOS_attack-HOIC",
    "DDOS_attack-LOIC-UDP",
    "DDoS_attacks-LOIC-HTTP",
    "DoS_attacks-GoldenEye",
    "DoS_attacks-Hulk",
    "DoS_attacks-SlowHTTPTest",
    "DoS_attacks-Slowloris",
    "FTP-BruteForce",
    "Infilteration",
    "SQL_Injection",
    "SSH-Bruteforce",
]


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _tex_escape(text: Any) -> str:
    s = str(text)
    for old, new in (
        ("\\", "\\textbackslash{}"),
        ("_", "\\_"),
        ("%", "\\%"),
        ("&", "\\&"),
        ("#", "\\#"),
    ):
        s = s.replace(old, new)
    return s


def _write_csv_and_tex(
    rows: List[Dict[str, Any]],
    headers: Sequence[str],
    csv_path: Path,
    tex_path: Path,
    caption: str,
    label: str,
    col_spec: str | None = None,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(headers))
        writer.writeheader()
        for row in rows:
            writer.writerow({h: row.get(h, "") for h in headers})

    spec = col_spec or ("l" + "r" * (len(headers) - 1))
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(h.replace("_", " ")) for h in headers) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        vals = []
        for h in headers:
            v = row.get(h, "")
            if isinstance(v, float):
                vals.append(f"{v:.4f}")
            else:
                vals.append(_tex_escape(v))
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _binary_cm_counts(eval_metrics: Dict[str, Any], benign_id: int = 0) -> Dict[str, int]:
    cm = np.array(eval_metrics["confusion_matrix"], dtype=np.int64)
    tn = int(cm[benign_id, benign_id])
    fp = int(cm[benign_id, :].sum() - tn)
    fn = int(cm[:, benign_id].sum() - tn)
    tp = int(cm.sum() - tn - fp - fn)
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def _per_class_f1_from_confusion(csv_path: Path) -> Dict[str, Dict[str, Any]]:
    lines = [ln.strip() for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    names = [n.strip() for n in lines[0].split(",")]
    mat = np.array([[int(x) for x in ln.split(",")] for ln in lines[1:]], dtype=np.int64)
    out: Dict[str, Dict[str, Any]] = {}
    for idx, name in enumerate(names):
        tp = int(mat[idx, idx])
        fp = int(mat[:, idx].sum() - tp)
        fn = int(mat[idx, :].sum() - tp)
        support = int(mat[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        out[name] = {"f1": f1, "support": support}
    return out


def _plot_threshold_fix(threshold_rows: List[Dict[str, Any]], fig_dir: Path) -> Path:
    weighted = [r for r in threshold_rows if "Weighted" in r["model"]]
    labels = [r["model"].replace(" Weighted (balanced_subsample)", " (RF)").replace(" Weighted (balanced)", "") for r in weighted]
    x = np.arange(len(labels))
    width = 0.25

    pre_p = [r["test"]["default_argmax"]["binary_precision"] for r in weighted]
    pre_r = [r["test"]["default_argmax"]["binary_recall"] for r in weighted]
    pre_f1 = [r["test"]["default_argmax"]["binary_f1"] for r in weighted]
    post_p = [r["test"]["tuned"]["binary_precision"] for r in weighted]
    post_r = [r["test"]["tuned"]["binary_recall"] for r in weighted]
    post_f1 = [r["test"]["tuned"]["binary_f1"] for r in weighted]
    taus = [r["chosen_threshold"] for r in weighted]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, title, p_vals, r_vals, f_vals in (
        (axes[0], "Weighted 100K (Default Decision Rule)", pre_p, pre_r, pre_f1),
        (axes[1], "Weighted 100K (Val-Selected Threshold)", post_p, post_r, post_f1),
    ):
        b1 = ax.bar(x - width, p_vals, width, label="Binary Precision", color="#2b6cb0")
        b2 = ax.bar(x, r_vals, width, label="Binary Recall", color="#38a169")
        b3 = ax.bar(x + width, f_vals, width, label="Binary F1", color="#d69e2e")
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        if ax is axes[1]:
            ax.set_xticklabels([f"{lbl}\n(tau*={t:.2f})" for lbl, t in zip(labels, taus)])
        else:
            ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.12)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Held-Out Test Score (4.475M flows)")
    axes[1].legend(loc="upper right", frameon=True, fontsize=8.5)
    fig.suptitle("Precision Collapse under Default Threshold vs. Validation-Only Threshold Calibration", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "fig1_threshold_precision_recall_fix.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_weighting_sweep(sweep_rows: List[Dict[str, Any]], fig_dir: Path) -> Path:
    models = ["Random Forest", "XGBoost", "PyTorch MLP"]
    alphas = [0.0, 0.25, 0.5, 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    for ax, model in zip(axes, models):
        sub = {r["alpha"]: r for r in sweep_rows if r["model"] == model}
        macro_f1 = [sub[a]["macro_f1"] for a in alphas]
        bin_f1 = [sub[a]["binary_f1"] for a in alphas]
        bin_ap = [sub[a]["binary_average_precision"] for a in alphas]
        ax.plot(alphas, macro_f1, marker="o", linewidth=2, label="Macro F1 (15-class)", color="#2b6cb0")
        ax.plot(alphas, bin_f1, marker="s", linewidth=2, label="Binary F1", color="#dd6b20")
        ax.plot(alphas, bin_ap, marker="^", linewidth=2, linestyle="--", label="Binary AP", color="#38a169")
        ax.set_xticks(alphas)
        ax.set_title(model)
        ax.set_xlabel("Weighting Exponent (alpha)")
        ax.set_ylim(0.30, 1.02)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Validation Score (1.71M flows)")
    axes[2].legend(loc="lower left", fontsize=8.5, frameon=True)
    fig.suptitle("Tempered Class Weighting Sweep: Balancing Binary Precision & Rare-Class Macro F1 (100K)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "fig2_weighting_alpha_sweep.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_budget_scaling(budget_rows: List[Dict[str, Any]], fig_dir: Path) -> Path:
    budgets = [100000, 300000, 500000]
    labels = ["100K", "300K", "500K"]
    series = [
        ("rf", "RF (alpha=0.5)", "#2b6cb0"),
        ("xgb", "XGBoost (alpha=0.5)", "#dd6b20"),
        ("mlp", "MLP (alpha=0.25)", "#38a169"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    metrics_cfg = [
        ("macro_f1", "Validation Macro F1", (0.48, 0.66)),
        ("binary_f1", "Validation Binary F1", (0.85, 0.98)),
        ("binary_average_precision", "Validation Binary AP", (0.88, 0.99)),
    ]
    for ax, (m_key, m_title, ylim) in zip(axes, metrics_cfg):
        for key, lbl, color in series:
            sub = {r["budget"]: r for r in budget_rows if r["model"] == key}
            vals = [sub[b][m_key] for b in budgets]
            ax.plot(labels, vals, marker="o", linewidth=2, label=lbl, color=color)
        ax.set_title(m_title)
        ax.set_xlabel("Training Sample Budget")
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Validation Metric")
    axes[2].legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.suptitle("Training-Budget Scaling (100K -> 300K -> 500K) on Corrected CICIDS Validation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "fig3_budget_scaling_curves.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_confusion_comparison(weighted_evals: Dict[str, Dict[str, Any]], improved_evals: Dict[str, Dict[str, Any]], fig_dir: Path) -> Path:
    models = [("rf", "RF"), ("xgb", "XGBoost"), ("mlp", "PyTorch MLP")]
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2))
    for col, (key, title) in enumerate(models):
        for row_idx, (src, regime) in enumerate(((weighted_evals, "Original Weighted 100K"), (improved_evals, "Selected Improved"))):
            cm_counts = _binary_cm_counts(src[key])
            mat = np.array([[cm_counts["tn"], cm_counts["fp"]], [cm_counts["fn"], cm_counts["tp"]]], dtype=np.float64)
            row_pct = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
            ax = axes[row_idx, col]
            ax.imshow(row_pct, cmap="Blues", vmin=0.0, vmax=1.0)
            for i in range(2):
                for j in range(2):
                    cnt = int(mat[i, j])
                    pct = 100.0 * row_pct[i, j]
                    txt_color = "white" if row_pct[i, j] > 0.55 else "black"
                    ax.text(j, i, f"{cnt:,}\n({pct:.1f}%)", ha="center", va="center", color=txt_color, fontsize=8.5, fontweight="bold")
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            ax.set_xticklabels(["Pred Benign", "Pred Attack"])
            ax.set_yticklabels(["True Benign", "True Attack"])
            ax.set_title(f"{title}: {regime}")
    fig.suptitle("Held-Out Test Binary Confusion Matrices (4.475M Flows): False-Positive Elimination", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = fig_dir / "fig4_confusion_matrices_weighted_vs_improved.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _plot_gnn_vs_improved(master_rows: List[Dict[str, Any]], fig_dir: Path) -> Path:
    order = [
        "RF Weighted (100K, s42)",
        "XGB Weighted (100K, s42)",
        "MLP Weighted (100K, s42)",
        "RF Improved (alpha=0.5, 500K, 3s mean)",
        "XGB Improved (alpha=0.5, 300K, 3s mean)",
        "MLP Improved (alpha=0.25, 300K, 3s mean)",
        "E-GraphSAGE (mean, full, 3s)",
        "E-GraphSAGE+Attn (full, 3s)",
    ]
    by_name = {r["Model"]: r for r in master_rows}
    selected = [by_name[name] for name in order if name in by_name]
    names = [r["Model"] for r in selected]
    y_pos = np.arange(len(names))

    acc = [float(r["Accuracy"]) for r in selected]
    macro = [float(r["Macro_F1"]) for r in selected]
    bin_f1 = [float(r["Binary_F1"]) for r in selected]
    h = 0.25

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    ax.barh(y_pos - h, acc, h, label="Accuracy", color="#2b6cb0")
    ax.barh(y_pos, bin_f1, h, label="Binary F1", color="#dd6b20")
    ax.barh(y_pos + h, macro, h, label="Macro F1 (15-class)", color="#38a169")
    for idx, (a, b, m) in enumerate(zip(acc, bin_f1, macro)):
        ax.text(a + 0.008, idx - h, f"{a:.3f}", va="center", fontsize=7.5)
        ax.text(b + 0.008, idx, f"{b:.3f}", va="center", fontsize=7.5)
        ax.text(m + 0.008, idx + h, f"{m:.3f}", va="center", fontsize=7.5)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.09)
    ax.set_xlabel("Held-Out Test Score (4,475,000 Flows)")
    ax.set_title("Corrected CICIDS Test Comparison: Original Baselines vs. Improved Baselines vs. GNNs", fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out = fig_dir / "fig5_gnn_vs_improved_baselines.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def _export_pdf_and_docx(export_dir: Path, md_text: str, fig_dir: Path) -> None:
    """Create PDF (Edge headless) and DOCX (uvx python-docx) copies in export_dir if available."""
    html_path = export_dir / "CICIDS_IMPROVEMENT_STUDY.html"
    pdf_path = export_dir / "CICIDS_IMPROVEMENT_STUDY.pdf"
    docx_path = export_dir / "CICIDS_IMPROVEMENT_STUDY.docx"

    # Build lightweight clean HTML with embedded figures
    html_lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>CS5814 Part 2 CICIDS-2018 Improvement Study</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:28px auto;line-height:1.45;color:#1a202c;}",
        "h1,h2,h3{color:#1a365d;} table{border-collapse:collapse;width:100%;margin:12px 0;font-size:12px;}",
        "th,td{border:1px solid #cbd5e0;padding:5px 7px;text-align:right;} th:first-child,td:first-child{text-align:left;}",
        "th{background:#edf2f7;} img{max-width:100%;height:auto;margin:10px 0;border:1px solid #e2e8f0;}",
        "code{background:#edf2f7;padding:1px 4px;border-radius:3px;} pre{background:#f7fafc;padding:10px;overflow:auto;}</style>",
        "</head><body>",
    ]
    in_table = False
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s[1:-1].split("|")]
            if all(set(c) <= {"-", ":"} for c in cells):
                continue
            if not in_table:
                html_lines.append("<table><thead><tr>" + "".join(f"<th>{c}</th>" for c in cells) + "</tr></thead><tbody>")
                in_table = True
            else:
                html_lines.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            continue
        if in_table:
            html_lines.append("</tbody></table>")
            in_table = False
        if s.startswith("# "):
            html_lines.append(f"<h1>{s[2:]}</h1>")
        elif s.startswith("## "):
            html_lines.append(f"<h2>{s[3:]}</h2>")
        elif s.startswith("### "):
            html_lines.append(f"<h3>{s[4:]}</h3>")
        elif s.startswith("![") and "](" in s:
            alt, path_part = s[2:-1].split("](", 1)
            rel_img = path_part.replace("\\", "/")
            html_lines.append(f"<div><img src='{rel_img}' alt='{alt}'/><p><em>{alt}</em></p></div>")
        elif s.startswith("- "):
            html_lines.append(f"<p>&bull; {s[2:]}</p>")
        elif s:
            html_lines.append(f"<p>{s}</p>")
    if in_table:
        html_lines.append("</tbody></table>")
    html_lines.append("</body></html>")
    html_path.write_text("\n".join(html_lines), encoding="utf-8")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        import subprocess
        subprocess.run(
            [str(edge), "--headless", "--disable-gpu", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
            check=False,
            capture_output=True,
        )

    # Best-effort DOCX build via uvx python-docx without mutating .venv
    uvx = shutil.which("uvx")
    if uvx:
        import subprocess
        helper = f"""
import docx
from docx.shared import Inches
doc = docx.Document()
for raw in {json.dumps(md_text)}.splitlines():
    s = raw.strip()
    if not s or s.startswith("|---"):
        continue
    if s.startswith("# "):
        doc.add_heading(s[2:], level=1)
    elif s.startswith("## "):
        doc.add_heading(s[3:], level=2)
    elif s.startswith("### "):
        doc.add_heading(s[4:], level=3)
    elif s.startswith("![") and "](" in s:
        alt, path_part = s[2:-1].split("](", 1)
        p = {json.dumps(str(export_dir))} + "/" + path_part.replace("\\\\", "/")
        try:
            doc.add_picture(p, width=Inches(6.2))
            doc.add_paragraph(alt)
        except Exception:
            doc.add_paragraph(s)
    else:
        doc.add_paragraph(s)
doc.save({json.dumps(str(docx_path))})
"""
        subprocess.run([uvx, "--with", "python-docx", "python", "-c", helper], check=False, capture_output=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 8 & 9 CICIDS improvement study deliverables.")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=ROOT / "reports" / "part2" / "improvement_study",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Optional local directory (e.g. Windows Documents export) to mirror deliverables.",
    )
    args = parser.parse_args()

    out_dir: Path = args.report_dir
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    weighted_eval = {
        m: _load_json(ROOT / "results" / "test_evaluation" / "cicids_episode" / m / "metrics.json")["evaluation"]
        for m in ("rf", "xgb", "mlp")
    }
    unweighted_eval = {
        m: _load_json(ROOT / "results" / "test_evaluation" / "cicids_episode_unweighted" / m / "metrics.json")["evaluation"]
        for m in ("rf", "xgb", "mlp")
    }
    improved_eval = {
        m: _load_json(ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / m / "metrics.json")["evaluation"]
        for m in ("rf", "xgb", "mlp")
    }

    threshold_rows = _load_json(ROOT / "results" / "improvement_study" / "threshold_analysis_summary.json")
    improved_thresh_rows = _load_json(ROOT / "results" / "improvement_study" / "improved_models_threshold_analysis.json")
    sweep_rows = _load_json(ROOT / "results" / "improvement_study" / "weighting_sweep" / "weighting_sweep_summary.json")
    budget_rows = _load_json(ROOT / "results" / "improvement_study" / "budget_scaling" / "budget_scaling_summary.json")
    seed_payload = _load_json(ROOT / "results" / "improvement_study" / "seed_stability" / "seed_stability_summary.json")
    seed_summary = seed_payload["summary"]
    integrity_audit = _load_json(ROOT / "results" / "improvement_study" / "data_integrity_leakage_audit.json")
    gnn_attn_pc = _per_class_f1_from_confusion(ROOT / "member3" / "results_cicids_episode" / "final_cicids_confusion_test.csv")

    # Table 1: Weighted vs Unweighted (100K Held-out Test)
    t1_rows: List[Dict[str, Any]] = []
    for key, label in (("rf", "Random Forest"), ("xgb", "XGBoost"), ("mlp", "PyTorch MLP")):
        for regime, src in (("Weighted (balanced)", weighted_eval[key]), ("Unweighted (none)", unweighted_eval[key])):
            cm = _binary_cm_counts(src)
            t1_rows.append(
                {
                    "Model": label,
                    "Weighting": regime,
                    "Accuracy": round(src["accuracy"], 4),
                    "Macro_F1": round(src["macro_f1"], 4),
                    "Weighted_F1": round(src["weighted_f1"], 4),
                    "Binary_Prec": round(src["binary_precision"], 4),
                    "Binary_Rec": round(src["binary_recall"], 4),
                    "Binary_F1": round(src["binary_f1"], 4),
                    "Binary_AP": round(src["binary_average_precision"], 4),
                    "Test_FP": cm["fp"],
                    "Test_FN": cm["fn"],
                }
            )
    _write_csv_and_tex(
        t1_rows,
        ["Model", "Weighting", "Accuracy", "Macro_F1", "Weighted_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP", "Test_FP", "Test_FN"],
        tables_dir / "table1_weighted_vs_unweighted_test.csv",
        tables_dir / "table1_weighted_vs_unweighted_test.tex",
        "Held-Out CICIDS Episode Test Comparison (4.475M flows, 100K train): Weighted vs. Unweighted.",
        "tab:cicids_weighted_vs_unweighted",
    )

    # Table 2: Threshold Calibration (Baseline Weighted/Unweighted + Improved Models)
    t2_rows: List[Dict[str, Any]] = []
    for entry in threshold_rows + improved_thresh_rows:
        pre = entry["test"]["default_argmax"]
        post = entry["test"]["tuned"]
        t2_rows.append(
            {
                "Model": entry["model"],
                "Val_Tau": round(entry["chosen_threshold"], 2),
                "Test_AP": round(entry["test"]["binary_ap"], 4),
                "Default_Prec": round(pre["binary_precision"], 4),
                "Default_Rec": round(pre["binary_recall"], 4),
                "Default_F1": round(pre["binary_f1"], 4),
                "Tuned_Prec": round(post["binary_precision"], 4),
                "Tuned_Rec": round(post["binary_recall"], 4),
                "Tuned_F1": round(post["binary_f1"], 4),
                "Delta_FP": entry["test"]["delta_fp"],
                "Delta_FN": entry["test"]["delta_fn"],
            }
        )
    _write_csv_and_tex(
        t2_rows,
        ["Model", "Val_Tau", "Test_AP", "Default_Prec", "Default_Rec", "Default_F1", "Tuned_Prec", "Tuned_Rec", "Tuned_F1", "Delta_FP", "Delta_FN"],
        tables_dir / "table2_threshold_calibration_test.csv",
        tables_dir / "table2_threshold_calibration_test.tex",
        "Validation-Selected Binary Threshold Calibration Evaluated on Frozen Held-Out CICIDS Test.",
        "tab:cicids_threshold_calibration",
    )

    # Table 3: Weighting Alpha Sweep (Validation)
    t3_rows = [
        {
            "Model": r["model"],
            "Alpha": r["alpha"],
            "Accuracy": round(r["accuracy"], 4),
            "Macro_F1": round(r["macro_f1"], 4),
            "Weighted_F1": round(r["weighted_f1"], 4),
            "Binary_Prec": round(r["binary_precision"], 4),
            "Binary_Rec": round(r["binary_recall"], 4),
            "Binary_F1": round(r["binary_f1"], 4),
            "Binary_AP": round(r["binary_average_precision"], 4),
        }
        for r in sweep_rows
    ]
    _write_csv_and_tex(
        t3_rows,
        ["Model", "Alpha", "Accuracy", "Macro_F1", "Weighted_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP"],
        tables_dir / "table3_weighting_alpha_sweep_val.csv",
        tables_dir / "table3_weighting_alpha_sweep_val.tex",
        "Tempered Inverse-Frequency Weighting Sweep (100K train, 1.71M CICIDS Validation).",
        "tab:cicids_alpha_sweep",
    )

    # Table 4: Budget Scaling (Validation)
    t4_rows = [
        {
            "Model": r["model"].upper(),
            "Alpha": r["weight_alpha"],
            "Budget": r["budget"],
            "Accuracy": round(r["accuracy"], 4),
            "Macro_F1": round(r["macro_f1"], 4),
            "Binary_Prec": round(r["binary_precision"], 4),
            "Binary_Rec": round(r["binary_recall"], 4),
            "Binary_F1": round(r["binary_f1"], 4),
            "Binary_AP": round(r["binary_average_precision"], 4),
            "Train_s": round(r["train_time_seconds"], 1),
            "Wall_s": round(r["wall_time_seconds"], 1) if r.get("wall_time_seconds") else "N/A",
            "Peak_RSS_MB": round(r["peak_rss_mb"], 1) if (r.get("peak_rss_mb") and r["budget"] == 500000) else "N/A",
        }
        for r in budget_rows
    ]
    _write_csv_and_tex(
        t4_rows,
        ["Model", "Alpha", "Budget", "Accuracy", "Macro_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP", "Train_s", "Wall_s", "Peak_RSS_MB"],
        tables_dir / "table4_budget_scaling_val.csv",
        tables_dir / "table4_budget_scaling_val.tex",
        "Training-Budget Scaling (100K, 300K, 500K) on Corrected CICIDS Validation.",
        "tab:cicids_budget_scaling",
    )

    # Table 5: 3-Seed Stability
    t5_rows = [
        {
            "Model": r["model"].upper(),
            "Alpha": r["weight_alpha"],
            "Budget": r["budget"],
            "Split": r["split"],
            "Accuracy": r["accuracy_fmt"],
            "Macro_F1": r["macro_f1_fmt"],
            "Binary_Prec": r["binary_precision_fmt"],
            "Binary_Rec": r["binary_recall_fmt"],
            "Binary_F1": r["binary_f1_fmt"],
            "Binary_AP": r["binary_average_precision_fmt"],
        }
        for r in seed_summary
    ]
    _write_csv_and_tex(
        t5_rows,
        ["Model", "Alpha", "Budget", "Split", "Accuracy", "Macro_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP"],
        tables_dir / "table5_seed_stability_improved.csv",
        tables_dir / "table5_seed_stability_improved.tex",
        "Three-Seed Stability (Seeds 42, 43, 44; mean +/- std) for Validation-Selected Improved Baselines.",
        "tab:cicids_seed_stability",
    )

    # Table 6: Master GNN vs Improved Baselines Held-Out Test Comparison
    seed_test_by_model = {r["model"]: r for r in seed_summary if r["split"] == "test"}
    imp_thresh_by_key = {
        "rf": improved_thresh_rows[0],
        "xgb": improved_thresh_rows[1],
        "mlp": improved_thresh_rows[2],
    }
    base_thresh_by_model = {r["model"]: r for r in threshold_rows}

    t6_rows: List[Dict[str, Any]] = []
    for key, disp in (("rf", "RF"), ("xgb", "XGB"), ("mlp", "MLP")):
        w = weighted_eval[key]
        t6_rows.append(
            {
                "Model": f"{disp} Weighted (100K, s42)",
                "Budget": "100,000",
                "Seeds": "1 (42)",
                "Accuracy": round(w["accuracy"], 4),
                "Macro_F1": round(w["macro_f1"], 4),
                "Weighted_F1": round(w["weighted_f1"], 4),
                "Binary_Prec": round(w["binary_precision"], 4),
                "Binary_Rec": round(w["binary_recall"], 4),
                "Binary_F1": round(w["binary_f1"], 4),
                "Binary_AP": round(w["binary_average_precision"], 4),
            }
        )
    for key, disp in (("rf", "RF"), ("xgb", "XGB"), ("mlp", "MLP")):
        u = unweighted_eval[key]
        t6_rows.append(
            {
                "Model": f"{disp} Unweighted (100K, s42)",
                "Budget": "100,000",
                "Seeds": "1 (42)",
                "Accuracy": round(u["accuracy"], 4),
                "Macro_F1": round(u["macro_f1"], 4),
                "Weighted_F1": round(u["weighted_f1"], 4),
                "Binary_Prec": round(u["binary_precision"], 4),
                "Binary_Rec": round(u["binary_recall"], 4),
                "Binary_F1": round(u["binary_f1"], 4),
                "Binary_AP": round(u["binary_average_precision"], 4),
            }
        )
    for key, full_name, disp in (
        ("rf", "RF Weighted (balanced_subsample)", "RF Weighted + Val-Tau"),
        ("xgb", "XGBoost Weighted (balanced)", "XGB Weighted + Val-Tau"),
        ("mlp", "MLP Weighted (balanced)", "MLP Weighted + Val-Tau"),
    ):
        tr = base_thresh_by_model[full_name]
        w = weighted_eval[key]
        t6_rows.append(
            {
                "Model": f"{disp} (tau*={tr['chosen_threshold']:.2f})",
                "Budget": "100,000",
                "Seeds": "1 (42)",
                "Accuracy": round(w["accuracy"], 4),
                "Macro_F1": round(w["macro_f1"], 4),
                "Weighted_F1": round(w["weighted_f1"], 4),
                "Binary_Prec": round(tr["test"]["tuned"]["binary_precision"], 4),
                "Binary_Rec": round(tr["test"]["tuned"]["binary_recall"], 4),
                "Binary_F1": round(tr["test"]["tuned"]["binary_f1"], 4),
                "Binary_AP": round(tr["test"]["binary_ap"], 4),
            }
        )
    for key, disp, cfg_str in (
        ("rf", "RF Improved (alpha=0.5, 500K, 3s mean)", "500,000"),
        ("xgb", "XGB Improved (alpha=0.5, 300K, 3s mean)", "300,000"),
        ("mlp", "MLP Improved (alpha=0.25, 300K, 3s mean)", "300,000"),
    ):
        st = seed_test_by_model[key]
        s42 = improved_eval[key]
        t6_rows.append(
            {
                "Model": disp,
                "Budget": cfg_str,
                "Seeds": "3 (42,43,44)",
                "Accuracy": round(st["accuracy_mean"], 4),
                "Macro_F1": round(st["macro_f1_mean"], 4),
                "Weighted_F1": round(st["weighted_f1_mean"], 4),
                "Binary_Prec": round(st["binary_precision_mean"], 4),
                "Binary_Rec": round(st["binary_recall_mean"], 4),
                "Binary_F1": round(st["binary_f1_mean"], 4),
                "Binary_AP": round(st["binary_average_precision_mean"], 4),
            }
        )
        itr = imp_thresh_by_key[key]
        t6_rows.append(
            {
                "Model": f"{disp.split(' (')[0]} + Val-Tau (s42, tau*={itr['chosen_threshold']:.2f})",
                "Budget": cfg_str,
                "Seeds": "1 (42)",
                "Accuracy": round(s42["accuracy"], 4),
                "Macro_F1": round(s42["macro_f1"], 4),
                "Weighted_F1": round(s42["weighted_f1"], 4),
                "Binary_Prec": round(itr["test"]["tuned"]["binary_precision"], 4),
                "Binary_Rec": round(itr["test"]["tuned"]["binary_recall"], 4),
                "Binary_F1": round(itr["test"]["tuned"]["binary_f1"], 4),
                "Binary_AP": round(itr["test"]["binary_ap"], 4),
            }
        )
    # Verified E-GraphSAGE rows from member3/results_cicids_episode/summary_3seeds.txt & gnn_vs_baselines_cicids_episode.csv
    t6_rows.extend(
        [
            {
                "Model": "E-GraphSAGE (mean, full, 3s)",
                "Budget": "13,295,000 (Full)",
                "Seeds": "3 (0,1,2)",
                "Accuracy": 0.9825,
                "Macro_F1": 0.6510,
                "Weighted_F1": 0.9833,
                "Binary_Prec": "N/A",
                "Binary_Rec": "N/A",
                "Binary_F1": 0.9390,
                "Binary_AP": "N/A",
            },
            {
                "Model": "E-GraphSAGE+Attn (full, 3s)",
                "Budget": "13,295,000 (Full)",
                "Seeds": "3 (0,1,2)",
                "Accuracy": 0.9813,
                "Macro_F1": 0.6720,
                "Weighted_F1": 0.9825,
                "Binary_Prec": "N/A",
                "Binary_Rec": "N/A",
                "Binary_F1": 0.9310,
                "Binary_AP": "N/A",
            },
        ]
    )
    _write_csv_and_tex(
        t6_rows,
        ["Model", "Budget", "Seeds", "Accuracy", "Macro_F1", "Weighted_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP"],
        tables_dir / "table6_final_gnn_vs_baselines.csv",
        tables_dir / "table6_final_gnn_vs_baselines.tex",
        "Held-Out CICIDS-2018 Episode Test Master Comparison (4,475,000 Flows). Note binary-thresholded rows preserve multiclass Macro/Weighted F1 from underlying argmax predictions.",
        "tab:cicids_master_comparison",
    )

    # Table 7: Per-Class F1 Comparison on Test
    class_names = improved_eval["rf"].get("class_names", CLASS_NAMES_FALLBACK)
    t7_rows: List[Dict[str, Any]] = []
    for cname in class_names:
        t7_rows.append(
            {
                "Class": cname,
                "Support": weighted_eval["rf"]["per_class"][cname]["support"],
                "RF_Wt_100K": round(weighted_eval["rf"]["per_class"][cname]["f1"], 4),
                "RF_Imp_500K": round(improved_eval["rf"]["per_class"][cname]["f1"], 4),
                "XGB_Wt_100K": round(weighted_eval["xgb"]["per_class"][cname]["f1"], 4),
                "XGB_Imp_300K": round(improved_eval["xgb"]["per_class"][cname]["f1"], 4),
                "MLP_Wt_100K": round(weighted_eval["mlp"]["per_class"][cname]["f1"], 4),
                "MLP_Imp_300K": round(improved_eval["mlp"]["per_class"][cname]["f1"], 4),
                "GNN_Attn_Full": round(gnn_attn_pc[cname]["f1"], 4),
            }
        )
    _write_csv_and_tex(
        t7_rows,
        ["Class", "Support", "RF_Wt_100K", "RF_Imp_500K", "XGB_Wt_100K", "XGB_Imp_300K", "MLP_Wt_100K", "MLP_Imp_300K", "GNN_Attn_Full"],
        tables_dir / "table7_per_class_f1_test.csv",
        tables_dir / "table7_per_class_f1_test.tex",
        "Per-Class Test F1 Scores on Corrected CICIDS-2018 Episode Split (Seed 42 Baselines vs. Shiyi E-GraphSAGE+Attention).",
        "tab:cicids_per_class_f1",
    )

    # Generate all 5 figures
    _plot_threshold_fix(threshold_rows, figures_dir)
    _plot_weighting_sweep(sweep_rows, figures_dir)
    _plot_budget_scaling(budget_rows, figures_dir)
    _plot_confusion_comparison(weighted_eval, improved_eval, figures_dir)
    _plot_gnn_vs_improved(t6_rows, figures_dir)

    # Write concise Markdown report
    rf_3s = seed_test_by_model["rf"]
    xgb_3s = seed_test_by_model["xgb"]
    mlp_3s = seed_test_by_model["mlp"]
    md_lines = [
        "# CS5814 Part 2: Final Controlled Improvement & Evaluation Study (CICIDS-2018 Episode Split)",
        "",
        "## 1. Executive Summary & Root Cause of Weighted Binary F1 Collapse",
        "- **Diagnosis**: On Shiyi's corrected CICIDS-2018 episode split (`13,295,000` train / `1,710,000` val / `4,475,000` test across 15 classes), full inverse-frequency `balanced` weighting (`alpha=1.0`) achieved high binary ranking (`Binary AP = 0.8578–0.9449`) but suffered catastrophic benign false positives (`942K–1.74M` false alarms out of `4,056,177` test Benign flows), collapsing Binary Precision to `0.1891–0.2890` and Binary F1 to `0.3170–0.4392`.",
        "- **Root Cause Verified on Validation Probabilities**: Under full `balanced` weights, more than 25% of validation Benign flows received `P(Attack) = 1 - P(Benign) >= 0.5069` (RF), `0.5962` (XGBoost), and `0.6804` (MLP), whereas Attack median `P(Attack)` exceeded `0.959`. The ranking separated attacks from benign traffic, but the `0.50` default probability cutoff sat squarely inside the weighted benign tail.",
        "- **Validation-First Protocol**: Every design decision (unweighted comparison, threshold `tau*`, tempered `alpha in {0.0, 0.25, 0.5, 1.0}`, and training-budget scaling `100K -> 300K -> 500K`) was selected strictly on the `1.71M`-flow validation split and frozen before single-shot evaluation on the `4.475M`-flow held-out test set.",
        "",
        "## 2. What Improved",
        f"- **Tempered Weighting + Moderate Budget Scaling**: Replacing `alpha=1.0` with `alpha=0.5` (`RF 500K`, `XGBoost 300K`) and `alpha=0.25` (`MLP 300K`) eliminated false-positive flooding while simultaneously raising multiclass Macro F1 across 3 seeds (`42, 43, 44`):",
        f"  - **RF (`alpha=0.5`, 500K, 3-seed test)**: Accuracy **`{rf_3s['accuracy_fmt']}`** (from `0.7720`), Macro F1 **`{rf_3s['macro_f1_fmt']}`** (from `0.5590`), Binary Precision **`{rf_3s['binary_precision_fmt']}`** (from `0.2890`), Binary F1 **`{rf_3s['binary_f1_fmt']}`** (from `0.4392`), Binary AP **`{rf_3s['binary_average_precision_fmt']}`**.",
        f"  - **XGBoost (`alpha=0.5`, 300K, 3-seed test)**: Accuracy **`{xgb_3s['accuracy_fmt']}`** (from `0.7432`), Macro F1 **`{xgb_3s['macro_f1_fmt']}`** (from `0.5093`), Binary Precision **`{xgb_3s['binary_precision_fmt']}`** (from `0.2683`), Binary F1 **`{xgb_3s['binary_f1_fmt']}`** (from `0.4191`), Binary AP **`{xgb_3s['binary_average_precision_fmt']}`**.",
        f"  - **PyTorch MLP (`alpha=0.25`, 300K, 3-seed test)**: Accuracy **`{mlp_3s['accuracy_fmt']}`** (from `0.5966`), Macro F1 **`{mlp_3s['macro_f1_fmt']}`** (from `0.4531`), Binary Precision **`{mlp_3s['binary_precision_fmt']}`** (from `0.1891`), Binary F1 **`{mlp_3s['binary_f1_fmt']}`** (from `0.3170`), Binary AP **`{mlp_3s['binary_average_precision_fmt']}`**.",
        f"- **Note on 3-Seed Variance**: Training scripts (`src/baselines/train_{{rf,xgb,mlp}}.py`) pass `DataLoader` default `seed=42`, so random seeds `{xgb_3s['seeds']}` vary RF tree/feature sampling (`std={rf_3s['macro_f1_std']:.4f}` Macro F1) and MLP initialization/minibatching (`std={mlp_3s['macro_f1_std']:.4f}` Macro F1), while XGBoost with `subsample=1.0, colsample_bytree=1.0` (`hist`) produces deterministic identical splits (`std=0.0000`) on the fixed 300K subset.",
        "- **Binary Detection Surpasses GNNs with 26x-44x Less Training Data**: All three improved tabular models now exceed E-GraphSAGE+Attention (`0.931`) on held-out test Binary F1 (`RF 500K`: `0.9484 +/- 0.0016` and `MLP 300K`: `0.9528 +/- 0.0035` also exceed `E-GraphSAGE mean` `0.939`) without using graph topology.",
        f"- **Threshold Calibration Alone (Without Retraining)**: Freezing validation-selected `tau*` restored Weighted 100K XGBoost and MLP to `{base_thresh_by_model['XGBoost Weighted (balanced)']['test']['tuned']['binary_f1']:.4f}` and `{base_thresh_by_model['MLP Weighted (balanced)']['test']['tuned']['binary_f1']:.4f}` test Binary F1 (removing `1.08M` and `1.74M` false positives), and shifted Improved `RF 500K` (`tau*={imp_thresh_by_key['rf']['chosen_threshold']:.2f}`) to `{imp_thresh_by_key['rf']['test']['tuned']['binary_f1']:.4f}`, `XGB 300K` (`tau*={imp_thresh_by_key['xgb']['chosen_threshold']:.2f}`) to `{imp_thresh_by_key['xgb']['test']['tuned']['binary_f1']:.4f}`, and `MLP 300K` (`tau*={imp_thresh_by_key['mlp']['chosen_threshold']:.2f}`) to `{imp_thresh_by_key['mlp']['test']['tuned']['binary_f1']:.4f}`.",
        "",
        "## 3. What Worsened or Remained Limited",
        "- **Multiclass Rare-Class Recall vs. Benign Precision Tradeoff**: Lowering `alpha` from `1.0` to `0.5/0.25` substantially improved overall Accuracy, Benign F1 (`0.864 -> 0.995` for RF), and Macro F1, yet ultra-rare or stealthy families (`Brute_Force_-Web`, `Brute_Force_-XSS`, `SQL_Injection`, `Infilteration`) still score near-zero or single-digit F1 on single-flow features, keeping tabular Macro F1 (`0.567–0.601`) below E-GraphSAGE (`0.651`) and E-GraphSAGE+Attention (`0.672`).",
        "- **MLP Saturation Beyond 300K & XGBoost 500K Threshold Drift**: On validation, the compact `(64, 32)` MLP peaked at `300K` (`Macro F1 = 0.6095` -> `0.5921` at `500K`), and `XGBoost alpha=0.5` at `500K` boosted AP to `0.9712` and Macro F1 to `0.5865` while conservative argmax dropped untuned Binary Recall to `0.8116`.",
        "",
        "## 4. Data Integrity & Leakage Disclosure",
        f"- **Split Isolation**: `{integrity_audit['graph_counts']['train']:,}` train / `{integrity_audit['graph_counts']['val']:,}` val / `{integrity_audit['graph_counts']['test']:,}` test `.npz` graphs with zero filename overlap, zero file SHA-256 overlap, 39 standardized features, benign index `0`, and `StandardScaler` fit strictly on `X_train.npy` (`n_samples_seen_ = {int(integrity_audit['scaler_check']['n_samples_seen']):,}`).",
        f"- **Exact Feature-Row Overlap Note**: Auditing rounded 39-feature rows across splits finds `{integrity_audit['exact_feature_overlap']['train_val_shared_unique_feature_rows']:,}` unique quantized vectors shared between train & val and `{integrity_audit['exact_feature_overlap']['train_test_shared_unique_feature_rows']:,}` between train & test—an inherent property of repetitive benign/DDoS NetFlow signatures across CICIDS capture days rather than file leakage.",
        "",
        "## 5. Paper Comparison & Recommendations",
        "- **Key IEEE Paper Takeaway**: Never compare a baseline trained with full `alpha=1.0` inverse-frequency cross-entropy against a GNN trained with `alpha=0.5` (`inverse_sqrt`) at a fixed `0.5` cutoff. Matching the GNN's `alpha=0.5` weighting scheme resolves the false-positive collapse and isolates the *true* inductive advantage of E-GraphSAGE+Attention: **`+0.07` Macro F1 on sparse multi-hop/rare attack families** (`DoS_attacks-Slowloris`, `Infilteration`, graph-correlated brute-force bursts) where per-flow tabular features lack neighborhood context.",
        "",
        "![Precision Recall Fix](figures/fig1_threshold_precision_recall_fix.png)",
        "![Weighting Alpha Sweep](figures/fig2_weighting_alpha_sweep.png)",
        "![Budget Scaling Curves](figures/fig3_budget_scaling_curves.png)",
        "![Confusion Matrices](figures/fig4_confusion_matrices_weighted_vs_improved.png)",
        "![GNN vs Improved Baselines](figures/fig5_gnn_vs_improved_baselines.png)",
    ]
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "CICIDS_IMPROVEMENT_STUDY.md").write_text(md_text, encoding="utf-8")

    # Standalone compilable LaTeX report + section
    tex_doc = "\n".join(
        [
            "\\documentclass[10pt,twocolumn]{article}",
            "\\usepackage[margin=0.7in]{geometry}",
            "\\usepackage{booktabs}",
            "\\usepackage{graphicx}",
            "\\usepackage{amsmath}",
            "\\begin{document}",
            "\\title{Controlled Improvement Study: Class Weighting, Threshold Calibration, and Budget Scaling on Episode-Split CICIDS-2018}",
            "\\author{CS5814 Part 2 Evaluation Report}",
            "\\date{}",
            "\\maketitle",
            "\\section{Root Cause Diagnosis of Weighted False-Positive Collapse}",
            "Earlier weighted Part~2 baselines used inverse-frequency weights ($\\alpha=1.0$), which shifted predicted attack probability $P(\\text{Attack}) = 1 - P(\\text{Benign})$ above $0.5$ on more than $25\\%$ of benign validation flows, lowering test Binary Precision to $0.189$--$0.289$ despite strong ranking (Binary AP $0.858$--$0.945$).",
            "\\section{Experimental Findings}",
            "Applying validation-only threshold calibration $\\tau^*$ or tempered inverse-frequency weighting ($\\alpha=0.5$ for Random Forest/XGBoost; $\\alpha=0.25$ for MLP) with moderate sample budgets (300K--500K flows) eliminates false-positive flooding and raises three-seed held-out test Binary F1 to $0.946$--$0.955$ while improving Macro F1.",
            "\\input{tables/table1_weighted_vs_unweighted_test.tex}",
            "\\input{tables/table2_threshold_calibration_test.tex}",
            "\\input{tables/table3_weighting_alpha_sweep_val.tex}",
            "\\input{tables/table4_budget_scaling_val.tex}",
            "\\input{tables/table5_seed_stability_improved.tex}",
            "\\input{tables/table6_final_gnn_vs_baselines.tex}",
            "\\input{tables/table7_per_class_f1_test.tex}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig1_threshold_precision_recall_fix.png}\\caption{Validation threshold calibration recovery.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig2_weighting_alpha_sweep.png}\\caption{Validation tempered weighting sweep.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig3_budget_scaling_curves.png}\\caption{Validation budget scaling curves.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig4_confusion_matrices_weighted_vs_improved.png}\\caption{Held-out test binary confusion matrices.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{figures/fig5_gnn_vs_improved_baselines.png}\\caption{Held-out test master comparison.}\\end{figure*}",
            "\\end{document}",
        ]
    )
    (out_dir / "cicids_improvement_study_section.tex").write_text(tex_doc + "\n", encoding="utf-8")

    # Export to Windows Documents directory if requested
    if args.export_dir is not None:
        exp_dir: Path = args.export_dir
        exp_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("tables", "figures"):
            dst_sub = exp_dir / sub
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(out_dir / sub, dst_sub)
        shutil.copy2(out_dir / "CICIDS_IMPROVEMENT_STUDY.md", exp_dir / "CICIDS_IMPROVEMENT_STUDY.md")
        shutil.copy2(out_dir / "cicids_improvement_study_section.tex", exp_dir / "cicids_improvement_study_section.tex")
        _export_pdf_and_docx(exp_dir, md_text, exp_dir / "figures")
        print(f"Exported improvement study package to {exp_dir}")

    print(f"Generated Part 2 improvement study reports under {out_dir}")


if __name__ == "__main__":
    main()
