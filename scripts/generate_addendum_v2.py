"""Priority 7: Generate non-destructive V2 addendum (Markdown, LaTeX, CSV, figures, PDF, DOCX)."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Sequence

ROOT = Path(__file__).resolve().parents[1]
MPL_DIR = ROOT / "results" / ".mplconfig"
MPL_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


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
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(headers))
        w.writeheader()
        for r in rows:
            w.writerow({h: r.get(h, "") for h in headers})

    spec = "l" + "r" * (len(headers) - 1)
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
    for r in rows:
        vals = [f"{r[h]:.4f}" if isinstance(r.get(h), float) else _tex_escape(r.get(h, "")) for h in headers]
        lines.append(" & ".join(vals) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table*}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_fixed_vs_independent_replicates(fixed_sum: List[Dict[str, Any]], indep_sum: List[Dict[str, Any]], fig_dir: Path) -> None:
    models = ["rf", "xgb", "mlp"]
    labels = ["RF\n(500K, alpha=0.5)", "XGBoost\n(300K, alpha=0.5)", "MLP\n(300K, alpha=0.25)"]
    fx = {r["model"]: r for r in fixed_sum if r["split"] == "test"}
    ix = {r["model"]: r for r in indep_sum if r["split"] == "test"}

    x = np.arange(len(models))
    w = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for ax, metric, title in (
        (axes[0], "macro_f1", "Held-Out Test Macro F1 (mean +/- std)"),
        (axes[1], "binary_f1", "Held-Out Test Binary F1 (mean +/- std)"),
    ):
        fx_m = [fx[m][f"{metric}_mean"] for m in models]
        fx_s = [fx[m][f"{metric}_std"] for m in models]
        ix_m = [ix[m][f"{metric}_mean"] for m in models]
        ix_s = [ix[m][f"{metric}_std"] for m in models]
        b1 = ax.bar(x - w / 2, fx_m, w, yerr=fx_s, capsize=4, label="Fixed-Sample Seed Stability", color="#4a5568")
        b2 = ax.bar(x + w / 2, ix_m, w, yerr=ix_s, capsize=4, label="Independent-Sample Replicates", color="#2b6cb0")
        for bars, stds in ((b1, fx_s), (b2, ix_s)):
            for bar, s in zip(bars, stds):
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + s + 0.01, f"{h:.3f}\n±{s:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, 1.08 if metric == "binary_f1" else 0.72)
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", frameon=True, fontsize=8.5)
    fig.suptitle("Fixed-Sample RNG Variance vs. True Independent-Sampling 3-Seed Replicates (4.475M Test)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "v2_fig1_fixed_vs_independent_replicates.png", dpi=300)
    plt.close(fig)


def _plot_pr_and_fixed_fpr(fpr_data: Dict[str, Any], fig_dir: Path) -> None:
    pr = fpr_data["pr_curves"]
    rows = fpr_data["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))

    curve_styles = [
        ("RF Improved (alpha=0.5, 500K)", "#2b6cb0", "-"),
        ("XGB Improved (alpha=0.5, 300K)", "#dd6b20", "-"),
        ("XGB Improved (alpha=0.5, 500K)", "#c53030", "-."),
        ("MLP Improved (alpha=0.25, 300K)", "#38a169", "-"),
        ("RF Weighted Baseline (alpha=1.0, 100K)", "#2b6cb0", ":"),
        ("XGB Weighted Baseline (alpha=1.0, 100K)", "#dd6b20", ":"),
    ]
    for name, color, ls in curve_styles:
        if name in pr:
            axes[0].plot(pr[name]["recall"], pr[name]["precision"], linestyle=ls, color=color, linewidth=1.8, label=f"{name} (AP={pr[name]['ap']:.3f})")
    axes[0].set_xlabel("Binary Attack Recall")
    axes[0].set_ylabel("Binary Attack Precision")
    axes[0].set_title("Held-Out Test Precision-Recall Curves (4.475M Flows)")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 1.03)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=7.5, frameon=True)

    fpr_labels = ["0.1%", "0.5%", "1.0%"]
    fpr_keys = ["fpr_0.1pct", "fpr_0.5pct", "fpr_1.0pct"]
    plot_models = [
        ("RF Improved (alpha=0.5, 500K)", "#2b6cb0", "-o"),
        ("XGB Improved (alpha=0.5, 300K)", "#dd6b20", "-s"),
        ("XGB Improved (alpha=0.5, 500K)", "#c53030", "--^"),
        ("MLP Improved (alpha=0.25, 300K)", "#38a169", "-D"),
        ("RF Weighted Baseline (alpha=1.0, 100K)", "#718096", ":x"),
        ("MLP Weighted Baseline (alpha=1.0, 100K)", "#805ad5", ":*"),
    ]
    by_mr = {(r["model"], r["operating_point"]): r for r in rows}
    for name, color, fmt in plot_models:
        recalls = [by_mr[(name, fk)]["test_recall"] for fk in fpr_keys]
        axes[1].plot(fpr_labels, recalls, fmt, color=color, linewidth=1.8, label=name)
    axes[1].set_xlabel("Validation-Selected Max Benign FPR Target")
    axes[1].set_ylabel("Held-Out Test Attack Recall")
    axes[1].set_title("Test Attack Recall at Frozen Validation FPR Operating Points")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=7.5, frameon=True)

    fig.tight_layout()
    fig.savefig(fig_dir / "v2_fig2_pr_curves_and_fixed_fpr.png", dpi=300)
    plt.close(fig)


def _plot_cross_dataset_v2(cd_rows: List[Dict[str, Any]], fig_dir: Path) -> None:
    c2u_test = [r for r in cd_rows if r["direction"] == "CICIDS -> UNSW" and r["target_split"] == "test" and r["decision_rule"] == "source_argmax"]
    u2c_test = [r for r in cd_rows if r["direction"] == "UNSW -> CICIDS" and r["target_split"] == "test"]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))

    names_c2u = [r["regime"].replace(" (alpha=0.5, ", "\n(a=0.5, ").replace(" (alpha=0.25, ", "\n(a=0.25, ").replace(" (100K, weighted)", "\n(100K wt)") for r in c2u_test]
    x = np.arange(len(c2u_test))
    w = 0.27
    axes[0].bar(x - w, [r["binary_f1"] for r in c2u_test], w, label="Binary F1", color="#2b6cb0")
    axes[0].bar(x, [r["binary_ap"] for r in c2u_test], w, label="Binary AP", color="#38a169")
    axes[0].bar(x + w, [r["fpr"] for r in c2u_test], w, label="False Positive Rate", color="#e53e3e")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names_c2u, fontsize=7.5)
    axes[0].set_ylim(0.0, 0.85)
    axes[0].set_title("Zero-Shot CICIDS -> UNSW Test (475K Flows, Argmax)")
    axes[0].set_ylabel("Score / Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Source-val tau effect on both directions
    models_u2c = ["RF Baseline (UNSW full, weighted)", "XGB Baseline (UNSW full, weighted)", "MLP Baseline (UNSW full, weighted)"]
    by_rd = {(r["regime"], r["decision_rule"]): r for r in u2c_test}
    xu = np.arange(len(models_u2c))
    w2 = 0.34
    axes[1].bar(xu - w2 / 2, [by_rd[(m, "source_argmax")]["binary_f1"] for m in models_u2c], w2, label="Argmax F1", color="#2b6cb0")
    axes[1].bar(xu + w2 / 2, [by_rd[(m, "source_val_tau")]["binary_f1"] for m in models_u2c], w2, label="Source-Val Tau* F1", color="#dd6b20")
    axes[1].set_xticks(xu)
    axes[1].set_xticklabels(["UNSW RF", "UNSW XGB", "UNSW MLP"])
    axes[1].set_ylim(0.0, 0.25)
    axes[1].set_title("UNSW -> CICIDS Test: Source-Val Threshold Transfer Failure")
    axes[1].set_ylabel("Target Binary F1")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(fig_dir / "v2_fig3_cross_dataset_v2_comparison.png", dpi=300)
    plt.close(fig)


def _plot_minority_deltas(per_class_csv: Path, fig_dir: Path) -> None:
    with open(per_class_csv, "r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    classes = [r["class_name"] for r in rows]
    rf_d = [float(r["rf_f1_delta_imp_vs_wt"]) for r in rows]
    xgb_d = [float(r["xgb_300k_f1_delta_vs_wt"]) for r in rows]
    mlp_d = [float(r["mlp_f1_delta_imp_vs_wt"]) for r in rows]

    y = np.arange(len(classes))
    h = 0.26
    fig, ax = plt.subplots(figsize=(11.5, 6.4))
    ax.barh(y - h, rf_d, h, label="RF Improved (500K, a=0.5) - Weighted 100K", color="#2b6cb0")
    ax.barh(y, xgb_d, h, label="XGB Improved (300K, a=0.5) - Weighted 100K", color="#dd6b20")
    ax.barh(y + h, mlp_d, h, label="MLP Improved (300K, a=0.25) - Weighted 100K", color="#38a169")
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r['class_name']} (n={int(r['test_support']):,})" for r in rows], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Held-Out Test Per-Class F1 Change (Improved vs. Original Weighted 100K)")
    ax.set_title("Per-Class F1 Gains & Regressions Under Tempered Weighting + Budget Scaling", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(fig_dir / "v2_fig4_minority_per_class_f1_deltas.png", dpi=300)
    plt.close(fig)


def _export_pdf_and_docx(export_dir: Path, md_text: str) -> None:
    html_path = export_dir / "CICIDS_IMPROVEMENT_ADDENDUM_V2.html"
    pdf_path = export_dir / "CICIDS_IMPROVEMENT_ADDENDUM_V2.pdf"
    docx_path = export_dir / "CICIDS_IMPROVEMENT_ADDENDUM_V2.docx"

    html_lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>CS5814 Part 2 Addendum V2</title>",
        "<style>body{font-family:Segoe UI,Arial,sans-serif;max-width:960px;margin:28px auto;line-height:1.45;color:#1a202c;}",
        "h1,h2,h3{color:#1a365d;} table{border-collapse:collapse;width:100%;margin:12px 0;font-size:11.5px;}",
        "th,td{border:1px solid #cbd5e0;padding:5px 6px;text-align:right;} th:first-child,td:first-child{text-align:left;}",
        "th{background:#edf2f7;} img{max-width:100%;height:auto;margin:10px 0;border:1px solid #e2e8f0;}</style>",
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
            html_lines.append(f"<div><img src='{path_part}' alt='{alt}'/><p><em>{alt}</em></p></div>")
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
        subprocess.run([str(edge), "--headless", "--disable-gpu", f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=False, capture_output=True)

    uvx = shutil.which("uvx")
    if uvx:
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
    parser = argparse.ArgumentParser(description="Generate non-destructive V2 research addendum.")
    parser.add_argument("--report-dir", type=Path, default=ROOT / "reports" / "part2" / "improvement_study_v2")
    parser.add_argument("--export-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.report_dir
    tables_dir = out_dir / "v2_tables"
    figures_dir = out_dir / "v2_figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    fixed_sum = _load_json(ROOT / "results" / "improvement_study" / "seed_stability" / "seed_stability_summary.json")["summary"]
    indep_payload = _load_json(ROOT / "results" / "improvement_study" / "independent_replicates" / "independent_replicate_summary.json")
    indep_sum = indep_payload["summary"]
    indep_overlap = indep_payload["pairwise_overlap"]
    xgb500_thresh = _load_json(ROOT / "results" / "improvement_study" / "xgb_500k_eval" / "threshold_summary.json")
    xgb300_eval = _load_json(ROOT / "results" / "test_evaluation" / "cicids_episode_improved" / "xgb" / "metrics.json")["evaluation"]
    xgb500_eval = _load_json(ROOT / "results" / "improvement_study" / "xgb_500k_eval" / "test_eval" / "metrics.json")["evaluation"]
    fpr_data = _load_json(ROOT / "results" / "improvement_study" / "operational_fpr" / "operational_fpr_summary.json")
    cd_data = _load_json(ROOT / "results" / "improvement_study" / "cross_dataset_v2" / "cross_dataset_v2_summary.json")
    deep_audit = _load_json(ROOT / "results" / "improvement_study" / "deep_integrity_and_ap_audit.json")

    # V2 Table 1: Fixed-Sample vs Independent-Sampling 3-Seed Replicates
    v2_t1: List[Dict[str, Any]] = []
    fx_map = {(r["model"], r["split"]): r for r in fixed_sum}
    in_map = {(r["model"], r["split"]): r for r in indep_sum}
    for m_key, disp in (("rf", "RF (500K, a=0.5)"), ("xgb", "XGBoost (300K, a=0.5)"), ("mlp", "MLP (300K, a=0.25)")):
        for split in ("val", "test"):
            fr = fx_map[(m_key, split)]
            ir = in_map[(m_key, split)]
            v2_t1.append({"Model": disp, "Protocol": "Fixed Sample (DataLoader s42)", "Split": split, "Accuracy": fr["accuracy_fmt"], "Macro_F1": fr["macro_f1_fmt"], "Binary_Prec": fr["binary_precision_fmt"], "Binary_Rec": fr["binary_recall_fmt"], "Binary_F1": fr["binary_f1_fmt"], "Binary_AP": fr["binary_average_precision_fmt"]})
            v2_t1.append({"Model": disp, "Protocol": "Independent Sampling (s42,43,44)", "Split": split, "Accuracy": ir["accuracy_fmt"], "Macro_F1": ir["macro_f1_fmt"], "Binary_Prec": ir["binary_precision_fmt"], "Binary_Rec": ir["binary_recall_fmt"], "Binary_F1": ir["binary_f1_fmt"], "Binary_AP": ir["binary_average_precision_fmt"]})
    _write_csv_and_tex(
        v2_t1,
        ["Model", "Protocol", "Split", "Accuracy", "Macro_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP"],
        tables_dir / "v2_table1_fixed_vs_independent_replicates.csv",
        tables_dir / "v2_table1_fixed_vs_independent_replicates.tex",
        "Fixed-Sample Seed Stability vs. Independent-Sampling Replicates (Seeds 42, 43, 44; mean +/- std).",
        "tab:v2_seed_replicates",
    )

    # V2 Table 2: XGBoost 300K vs 500K Comparison
    imp_thresh = {r["model"]: r for r in _load_json(ROOT / "results" / "improvement_study" / "improved_models_threshold_analysis.json")}
    xgb300_t = imp_thresh["XGBoost Improved (alpha=0.5, 300K)"]
    v2_t2 = [
        {"Config": "XGB 300K (a=0.5) Default Argmax", "Macro_F1": round(xgb300_eval["macro_f1"], 4), "Weighted_F1": round(xgb300_eval["weighted_f1"], 4), "Tau": "argmax", "Bin_Prec": round(xgb300_eval["binary_precision"], 4), "Bin_Rec": round(xgb300_eval["binary_recall"], 4), "Bin_F1": round(xgb300_eval["binary_f1"], 4), "Bin_AP": round(xgb300_eval["binary_average_precision"], 4)},
        {"Config": "XGB 300K (a=0.5) + Val Tau*", "Macro_F1": round(xgb300_eval["macro_f1"], 4), "Weighted_F1": round(xgb300_eval["weighted_f1"], 4), "Tau": round(xgb300_t["chosen_threshold"], 2), "Bin_Prec": round(xgb300_t["test"]["tuned"]["binary_precision"], 4), "Bin_Rec": round(xgb300_t["test"]["tuned"]["binary_recall"], 4), "Bin_F1": round(xgb300_t["test"]["tuned"]["binary_f1"], 4), "Bin_AP": round(xgb300_eval["binary_average_precision"], 4)},
        {"Config": "XGB 500K (a=0.5) Default Argmax", "Macro_F1": round(xgb500_eval["macro_f1"], 4), "Weighted_F1": round(xgb500_eval["weighted_f1"], 4), "Tau": "argmax", "Bin_Prec": round(xgb500_eval["binary_precision"], 4), "Bin_Rec": round(xgb500_eval["binary_recall"], 4), "Bin_F1": round(xgb500_eval["binary_f1"], 4), "Bin_AP": round(xgb500_eval["binary_average_precision"], 4)},
        {"Config": "XGB 500K (a=0.5) + Val Tau*", "Macro_F1": round(xgb500_eval["macro_f1"], 4), "Weighted_F1": round(xgb500_eval["weighted_f1"], 4), "Tau": round(xgb500_thresh["chosen_threshold"], 2), "Bin_Prec": round(xgb500_thresh["test"]["tuned"]["binary_precision"], 4), "Bin_Rec": round(xgb500_thresh["test"]["tuned"]["binary_recall"], 4), "Bin_F1": round(xgb500_thresh["test"]["tuned"]["binary_f1"], 4), "Bin_AP": round(xgb500_eval["binary_average_precision"], 4)},
    ]
    _write_csv_and_tex(
        v2_t2,
        ["Config", "Macro_F1", "Weighted_F1", "Tau", "Bin_Prec", "Bin_Rec", "Bin_F1", "Bin_AP"],
        tables_dir / "v2_table2_xgb_300k_vs_500k_test.csv",
        tables_dir / "v2_table2_xgb_300k_vs_500k_test.tex",
        "Held-Out CICIDS Test Comparison: XGBoost 300K vs. 500K (alpha=0.5, seed 42) under Argmax and Frozen Validation Tau*.",
        "tab:v2_xgb_500k",
    )

    # V2 Table 3: Operational Fixed-FPR Table
    v2_t3 = [
        {
            "Model": r["model"],
            "Rule": r["operating_point"],
            "Threshold": r["frozen_threshold"],
            "Test_FPR_Pct": round(100.0 * r["test_fpr"], 3),
            "Precision": round(r["test_precision"], 4),
            "Recall": round(r["test_recall"], 4),
            "Binary_F1": round(r["test_f1"], 4),
            "FP": r["test_fp"],
            "FN": r["test_fn"],
            "Alert_Pct": round(100.0 * r["test_alert_rate"], 2),
        }
        for r in fpr_data["rows"]
    ]
    _write_csv_and_tex(
        v2_t3,
        ["Model", "Rule", "Threshold", "Test_FPR_Pct", "Precision", "Recall", "Binary_F1", "FP", "FN", "Alert_Pct"],
        tables_dir / "v2_table3_operational_fpr_test.csv",
        tables_dir / "v2_table3_operational_fpr_test.tex",
        "Operational False-Positive Rate Evaluation on Held-Out CICIDS Test (4,475,000 Flows; Thresholds Frozen on Validation).",
        "tab:v2_operational_fpr",
    )

    # V2 Table 4: Cross-Dataset Transfer V2 (Test split)
    v2_t4 = [
        {
            "Direction": r["direction"],
            "Model": r["regime"],
            "Rule": r["decision_rule"],
            "Source_Tau": r["source_val_tau"],
            "Precision": round(r["binary_precision"], 4),
            "Recall": round(r["binary_recall"], 4),
            "Binary_F1": round(r["binary_f1"], 4),
            "Binary_AP": round(r["binary_ap"], 4),
            "FPR_Pct": round(100.0 * r["fpr"], 2),
        }
        for r in cd_data["rows"]
        if r["target_split"] == "test"
    ]
    _write_csv_and_tex(
        v2_t4,
        ["Direction", "Model", "Rule", "Source_Tau", "Precision", "Recall", "Binary_F1", "Binary_AP", "FPR_Pct"],
        tables_dir / "v2_table4_cross_dataset_v2_test.csv",
        tables_dir / "v2_table4_cross_dataset_v2_test.tex",
        "Zero-Shot Cross-Dataset Test Transfer with Source-Validation Thresholds (CICIDS <-> UNSW).",
        "tab:v2_cross_dataset",
    )

    shutil.copy2(ROOT / "results" / "improvement_study" / "minority_error_analysis" / "top_confusion_pairs.csv", tables_dir / "v2_table5_top_confusion_pairs.csv")
    shutil.copy2(ROOT / "results" / "improvement_study" / "minority_error_analysis" / "per_class_comparison_all_regimes.csv", tables_dir / "v2_table6_per_class_all_regimes.csv")

    # Figures
    _plot_fixed_vs_independent_replicates(fixed_sum, indep_sum, figures_dir)
    _plot_pr_and_fixed_fpr(fpr_data, figures_dir)
    _plot_cross_dataset_v2(cd_data["rows"], figures_dir)
    _plot_minority_deltas(ROOT / "results" / "improvement_study" / "minority_error_analysis" / "per_class_comparison_all_regimes.csv", figures_dir)

    # Concise Markdown Addendum V2
    in_test = {r["model"]: r for r in indep_sum if r["split"] == "test"}
    dl_ov = deep_audit["dataloader_seed_overlap"]
    sh_ov = deep_audit["shared_quantized_feature_overlap"]
    ap_inv = deep_audit["ap_float32_delta_investigation"]

    md_lines = [
        "# CS5814 Part 2 Addendum V2: Multi-Seed Replicates, Operational FPR, Transfer & Integrity Audit",
        "",
        "## 1. Corrected Multi-Seed Reproducibility (Fixed-Sample vs. Independent Sampling)",
        f"- **Root Bug Fixed**: `src/baselines/train_{{rf,xgb,mlp}}.py` previously omitted `seed=args.seed` when constructing `DataLoader`, keeping `self.seed = 42` across seeds 42/43/44. Even after wiring `seed=args.seed`, `DataLoader.load_training()` streams sorted `train_graph_00000..02658.npz` files and takes all edges whenever `len(idx) <= needed`, sharing **{dl_ov['shared_unique_rows_42_vs_43']:,} / {dl_ov['unique_quantized_rows_by_seed']['42']:,} ({100.0 * dl_ov['shared_unique_rows_42_vs_43'] / dl_ov['unique_quantized_rows_by_seed']['42']:.2f}%)** quantized 300K rows between seeds 42 and 43.",
        f"- **Genuine Independent-Sampling Replicates**: Drawing true uniform per-class samples across all 2,659 training graphs (`seeds 42, 43, 44`) reduced 300K/500K pairwise replicate overlap to **{indep_overlap['300000']['pct_42_43']:.2f}%** (`300K`) and **{indep_overlap['500000']['pct_42_43']:.2f}%** (`500K`), with all 6 sample SHA-256 hashes distinct. Furthermore, eliminating `DataLoader`'s chronological prefix bias (which previously exhausted majority-class budgets on early `train_graph_00000..00150` files) boosted all three models dramatically:",
        f"  - **RF (`500K, alpha=0.5`, test)**: Macro F1 **`{in_test['rf']['macro_f1_fmt']}`** (vs fixed-prefix `0.6026 +/- 0.0035`, surpassing `E-GraphSAGE mean` `0.6510`), Binary F1 **`{in_test['rf']['binary_f1_fmt']}`**, AP **`{in_test['rf']['binary_average_precision_fmt']}`**.",
        f"  - **XGBoost (`300K, alpha=0.5`, test)**: Macro F1 **`{in_test['xgb']['macro_f1_fmt']}`** (vs fixed-prefix `0.5361 +/- 0.0000`), Binary F1 **`{in_test['xgb']['binary_f1_fmt']}`**, AP **`{in_test['xgb']['binary_average_precision_fmt']}`** (genuine sampling+seed variance revealed!).",
        f"  - **MLP (`300K, alpha=0.25`, test)**: Macro F1 **`{in_test['mlp']['macro_f1_fmt']}`** (vs fixed-prefix `0.5449 +/- 0.0384`), Binary F1 **`{in_test['mlp']['binary_f1_fmt']}`**, AP **`{in_test['mlp']['binary_average_precision_fmt']}`**.",
        "",
        "## 2. XGBoost 500K (`alpha=0.5`) Threshold Evaluation",
        f"- Reusing `xgb_500k_alpha_0.5_seed_42`, validation `Macro F1 = 0.5865` vs `0.5543` (300K), while default argmax test `Binary F1` dipped to **`{xgb500_eval['binary_f1']:.4f}`** (`Recall = {xgb500_eval['binary_recall']:.4f}`) due to **`74,001 DDOS_attack-HOIC` flows (`35.84%`)** falling back to Benign.",
        f"- Freezing validation-selected **`tau* = {xgb500_thresh['chosen_threshold']:.2f}`** recovered held-out test Binary F1 to **`{xgb500_thresh['test']['tuned']['binary_f1']:.4f}`** (`Prec={xgb500_thresh['test']['tuned']['binary_precision']:.4f}, Rec={xgb500_thresh['test']['tuned']['binary_recall']:.4f}, AP={xgb500_eval['binary_average_precision']:.4f}`) with higher 15-class `Macro F1` (`{xgb500_eval['macro_f1']:.4f}` vs `{xgb300_eval['macro_f1']:.4f}`), though **XGB 300K (`tau*=0.60`)** still leads slightly on peak Binary F1 (**`0.9625`** vs `0.9576`) and untuned Binary F1 (`0.9315` vs `0.8412`).",
        "",
        "## 3. Operational Fixed-FPR Operating Points (0.1%, 0.5%, 1.0%)",
        "- At strict **val FPR <= 0.1%**, **XGBoost 300K (`alpha=0.5`, `tau=0.5975`)** achieves **`0.079%` test FPR** (`3,191` false alarms out of `4,056,177` Benign flows), **`93.47%` attack recall**, **`99.19%` precision**, and **`0.9625` Binary F1** (`8.82%` alert rate).",
        "- At **val FPR <= 0.5%**, **RF 500K (`tau=0.3078`)** achieves `0.596%` test FPR and `94.66%` recall (`F1=0.9446`), and **MLP 300K (`tau=0.1951`)** reaches `0.323%` test FPR and `92.98%` recall (`F1=0.9483`). By contrast, the original weighted `alpha=1.0` MLP required `tau=1.0000` at 0.1% FPR (`0%` recall).",
        "- **CICIDS GNN Gap**: `member3/predictions/` contains UNSW GNN probability `.npz` files only; CICIDS E-GraphSAGE+Attention has saved `summary_3seeds.txt` and `final_cicids_confusion_test.csv` only (`multiclass_argmax` implies `0.663%` test FPR, `26,901` FP, `96.54%` binary recall, `0.9513` single-run seed confusion Binary F1).",
        "",
        "## 4. Zero-Shot Cross-Dataset Transfer (`CICIDS <-> UNSW`)",
        "- **Improved CICIDS models do NOT solve zero-shot cross-dataset transfer**: `MLP Improved (300K)` raised `CICIDS -> UNSW` test AP (`0.0676 -> 0.0945`) and lowered UNSW FPR (`69.95% -> 13.43%`), yet Binary F1 declined (`0.1538 -> 0.1280`) as Attack Recall dropped (`0.8195 -> 0.1845`). `RF Improved` (`AP=0.0393`) and `XGB 300K` (`AP=0.0533`) remained weak; applying `tau*=0.44` to `RF Improved` exploded UNSW FPR to `47.20%`, and `UNSW -> CICIDS` source-validation thresholds (`0.88–0.99`) collapsed CICIDS attack recall to `1.3%–3.0%`.",
        "",
        "## 5. Minority-Class & Confusion Matrix Analysis",
        "- Top persistent error mechanisms across 4.475M test flows: (a) **91.5%–99.9% of `Infilteration` (`23,157` flows)** is misclassified as Benign across all improved tabular models; (b) **`FTP-BruteForce` <-> `DoS_attacks-SlowHTTPTest` <-> `SSH-Bruteforce` triad confusion** (`MLP 300K` assigns `100.0%` of `SlowHTTPTest` to `FTP-BruteForce`); (c) reducing `alpha` to `0.25` for MLP dropped `Brute_Force_-Web`, `SlowHTTPTest`, `Infilteration`, and `SQL_Injection` F1 to `0.0` while raising `SSH-Bruteforce` (`0.665 -> 0.992`), `FTP-BruteForce` (`0.406 -> 0.781`), and `Slowloris` (`0.064 -> 0.442`); (d) `RF 500K (alpha=0.5)` raised `Slowloris` F1 (`0.478 -> 0.756`) while keeping `Brute_Force_-XSS` (`0.189`) and `SQL_Injection` (`0.176`) non-zero.",
        "",
        "## 6. Deep Feature-Overlap & AP Recomputation Audit",
        f"- **Shared Feature Rows (`train ∩ test`)**: **{sh_ov['test_flows_matching_any_train_quantized_vector']:,} / 4,475,000 test flows (`12.23%`)** match one of `{sh_ov['shared_unique_quantized_feature_vectors']:,}` 4-decimal quantized train vectors (`547,052` same-label; `475,773` Benign, `71,555` Attack—including 100% of test `FTP-BruteForce` and `DoS_attacks-SlowHTTPTest`). `split_cicids_episode.py` deduplicated raw rows with `SELECT DISTINCT *` and split chronologically by episode date, so repeated NetFlow protocol bursts share identical normalized 39-feature signatures across episodes; raw `NF-CICIDS2018-v3.csv` timestamps/IPs are not mounted on disk (unresolved limitation).",
        f"- **Exact `0.002608` AP Delta Solved (`0.0` Error)**: Under **NumPy 2.x NEP 50**, `compute_proba_metrics()` evaluates `1.0 - y_score[:, benign_id]` in **`float32`** when passed PyTorch softmax `float32` probabilities (`1,262,056` unique scores, `AP = {ap_inv['reported_validation_ap']:.16f}`). Casting `predictions.npz` to `float64` before `1.0 - p0` leaves sub-`1e-7` mantissa differences that alter PR-curve tie weights (`AP = {ap_inv['recomputed_ap_from_1_minus_p0_float32']:.16f}`, delta `0.002608`), whereas evaluating `1.0 - p32[:, 0]` directly matches `metrics.json` to **`0.0` across all 16 digits**.",
        "",
        "## 7. Final Recommended Configurations",
        "- **Binary Alerting / Tight-FPR Operations**: **XGBoost `300K, alpha=0.5` @ `tau*=0.60` (`val_FPR <= 0.1%`)** -> `0.079%` test FPR, `0.9919` precision, `0.9347` recall, **`0.9625` Binary F1**.",
        f"- **Best Multiclass Tabular Baseline**: **Random Forest `500K, alpha=0.5`** -> **`{fx_map[('rf', 'test')]['macro_f1_fmt']}`** fixed-sample / **`{in_test['rf']['macro_f1_fmt']}`** independent-sample test Macro F1, `{in_test['rf']['binary_f1_fmt']}` Binary F1, `{in_test['rf']['binary_average_precision_fmt']}` AP (`0.9554` Binary F1 @ `tau*=0.44`).",
        f"- **Fastest High-Accuracy Tabular Model**: **PyTorch MLP `300K, alpha=0.25`** -> `{in_test['mlp']['accuracy_fmt']}` accuracy, `{in_test['mlp']['binary_f1_fmt']}` untuned Binary F1 (`>2.5M flows/sec` CPU inference), noting rare-class zeroing below `alpha=0.5`.",
        "- **Best Overall Multiclass Detector**: **E-GraphSAGE + Attention (`13.3M` full graph)** -> **`0.672 +/- 0.011`** Macro F1 via neighborhood aggregation on sparse/stealthy attacks.",
        "",
        "![Fixed vs Independent Replicates](v2_figures/v2_fig1_fixed_vs_independent_replicates.png)",
        "![PR Curves and Fixed FPR](v2_figures/v2_fig2_pr_curves_and_fixed_fpr.png)",
        "![Cross Dataset Transfer V2](v2_figures/v2_fig3_cross_dataset_v2_comparison.png)",
        "![Minority Class Deltas](v2_figures/v2_fig4_minority_per_class_f1_deltas.png)",
    ]
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "CICIDS_IMPROVEMENT_ADDENDUM_V2.md").write_text(md_text, encoding="utf-8")

    tex_doc = "\n".join(
        [
            "\\documentclass[10pt,twocolumn]{article}",
            "\\usepackage[margin=0.7in]{geometry}",
            "\\usepackage{booktabs}",
            "\\usepackage{graphicx}",
            "\\begin{document}",
            "\\title{Part 2 Research Addendum V2: Reproducibility, Operational FPR, Zero-Shot Transfer, and Audit}",
            "\\author{CS5814 Graph-Based Network Intrusion Detection}",
            "\\date{}",
            "\\maketitle",
            "\\section{Independent Replicates, Operational FPR, Transfer, and Audit}",
            "This addendum documents fixed-sample vs. independent-sampling 3-seed replicates, XGBoost 500K calibration ($\\tau^*=0.54$), operational FPR operating points ($0.1\\%, 0.5\\%, 1.0\\%$), zero-shot cross-dataset transfer ($\\text{CICIDS}\\leftrightarrow\\text{UNSW}$), minority-class error patterns, and the exact NumPy 2.x NEP 50 \\texttt{float32} mechanism explaining the 0.002608 AP delta.",
            "\\input{v2_tables/v2_table1_fixed_vs_independent_replicates.tex}",
            "\\input{v2_tables/v2_table2_xgb_300k_vs_500k_test.tex}",
            "\\input{v2_tables/v2_table3_operational_fpr_test.tex}",
            "\\input{v2_tables/v2_table4_cross_dataset_v2_test.tex}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{v2_figures/v2_fig1_fixed_vs_independent_replicates.png}\\caption{Fixed-sample vs. independent-sampling 3-seed replicates.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{v2_figures/v2_fig2_pr_curves_and_fixed_fpr.png}\\caption{Precision-recall curves and operational FPR recall.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{v2_figures/v2_fig3_cross_dataset_v2_comparison.png}\\caption{Updated zero-shot cross-dataset transfer.}\\end{figure*}",
            "\\begin{figure*}[t]\\centering\\includegraphics[width=0.92\\textwidth]{v2_figures/v2_fig4_minority_per_class_f1_deltas.png}\\caption{Per-class F1 deltas across regimes.}\\end{figure*}",
            "\\end{document}",
        ]
    )
    (out_dir / "cicids_improvement_addendum_v2.tex").write_text(tex_doc + "\n", encoding="utf-8")

    if args.export_dir is not None:
        exp: Path = args.export_dir
        exp.mkdir(parents=True, exist_ok=True)
        for sub in ("v2_tables", "v2_figures"):
            dst = exp / sub
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(out_dir / sub, dst)
        shutil.copy2(out_dir / "CICIDS_IMPROVEMENT_ADDENDUM_V2.md", exp / "CICIDS_IMPROVEMENT_ADDENDUM_V2.md")
        shutil.copy2(out_dir / "cicids_improvement_addendum_v2.tex", exp / "cicids_improvement_addendum_v2.tex")
        _export_pdf_and_docx(exp, md_text)
        print(f"Exported non-destructive V2 addendum to {exp}")

    print(f"Generated V2 addendum under {out_dir}")


if __name__ == "__main__":
    main()
