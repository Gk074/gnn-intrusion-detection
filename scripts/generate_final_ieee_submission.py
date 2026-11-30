"""Generate Gokul's final IEEEtran Part 2 section, consolidated table, PDF/DOCX, and export."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
from typing import Any, Dict, List, Sequence


ROOT = Path(__file__).resolve().parents[1]


def _load_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _load_csv(p: Path) -> List[Dict[str, str]]:
    with open(p, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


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


def _write_csv_and_ieee_table(
    rows: List[Dict[str, Any]],
    headers: Sequence[str],
    display_headers: Sequence[str],
    csv_path: Path,
    tex_path: Path,
    caption: str,
    label: str,
    two_column: bool = True,
    group_break_after: set[int] | None = None,
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(headers))
        w.writeheader()
        for r in rows:
            w.writerow({h: r.get(h, "") for h in headers})

    env = "table*" if two_column else "table"
    width_macro = r"\textwidth" if two_column else r"\columnwidth"
    spec = "l" * 2 + "r" * (len(headers) - 2) if headers[0] == "Stage" else "l" + "r" * (len(headers) - 1)
    lines = [
        f"\\begin{{{env}}}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\scriptsize",
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\resizebox{{{width_macro}}}{{!}}{{%",
        f"\\begin{{tabular}}{{{spec}}}",
        "\\toprule",
        " & ".join(_tex_escape(dh) for dh in display_headers) + " \\\\",
        "\\midrule",
    ]
    for idx, r in enumerate(rows):
        vals = [f"{r[h]:.4f}" if isinstance(r.get(h), float) else _tex_escape(r.get(h, "")) for h in headers]
        lines.append(" & ".join(vals) + " \\\\")
        if group_break_after and idx in group_break_after:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", f"\\end{{{env}}}"])
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_consolidated_rows() -> tuple[List[Dict[str, Any]], set[int]]:
    """Assemble the single consolidated table from verified V1, V2, UNSW, and GNN artifacts."""
    unsw_rows = {
        (r["Model"], r["Split"]): r
        for r in _load_csv(ROOT / "reports" / "part2" / "tables" / "val_vs_test_unsw.csv")
    }
    wt_eval = {
        m: _load_json(ROOT / "results" / "test_evaluation" / "cicids_episode" / m / "metrics.json")["evaluation"]
        for m in ("rf", "xgb", "mlp")
    }
    unwt_eval = {
        m: _load_json(ROOT / "results" / "test_evaluation" / "cicids_episode_unweighted" / m / "metrics.json")["evaluation"]
        for m in ("rf", "xgb", "mlp")
    }
    fixed_sum = {
        (r["model"], r["split"]): r
        for r in _load_json(ROOT / "results" / "improvement_study" / "seed_stability" / "seed_stability_summary.json")["summary"]
    }
    xgb500_eval = _load_json(ROOT / "results" / "improvement_study" / "xgb_500k_eval" / "test_eval" / "metrics.json")["evaluation"]
    xgb500_t = _load_json(ROOT / "results" / "improvement_study" / "xgb_500k_eval" / "threshold_summary.json")
    indep_sum = {
        (r["model"], r["split"]): r
        for r in _load_json(ROOT / "results" / "improvement_study" / "independent_replicates" / "independent_replicate_summary.json")["summary"]
    }

    rows: List[Dict[str, Any]] = []
    breaks: set[int] = set()

    # Stage 1: UNSW-NB15 Full Baselines (Preserved Earlier Checkpoint II Stage)
    for m_name, key in (("Random Forest", "rf"), ("XGBoost", "xgb"), ("PyTorch MLP", "mlp")):
        u = unsw_rows[(m_name, "Held-Out Test")]
        rows.append(
            {
                "Stage": "Stage 1: UNSW (10-cls)",
                "Model": f"{m_name} (full, wt)",
                "Budget": "1,670,000",
                "Seeds": "1 (42)",
                "Accuracy": f"{float(u['Accuracy']):.4f}",
                "Macro_F1": f"{float(u['Macro_F1']):.4f}",
                "Weighted_F1": f"{float(u['Weighted_F1']):.4f}",
                "Binary_Prec": f"{float(u['Binary_Precision']):.4f}",
                "Binary_Rec": f"{float(u['Binary_Recall']):.4f}",
                "Binary_F1": f"{float(u['Binary_F1']):.4f}",
                "Binary_AP": f"{float(u['Binary_AP']):.4f}",
            }
        )
    rows.append(
        {
            "Stage": "Stage 1: UNSW (10-cls)",
            "Model": "E-GraphSAGE (inv_sqrt)",
            "Budget": "1,670,000",
            "Seeds": "3 (0,1,2)",
            "Accuracy": "0.9690",
            "Macro_F1": "0.5110 +/- 0.0030",
            "Weighted_F1": "0.9710",
            "Binary_Prec": "N/A",
            "Binary_Rec": "N/A",
            "Binary_F1": "0.9530",
            "Binary_AP": "N/A",
        }
    )
    breaks.add(len(rows) - 1)

    # Stage 2: Earlier CICIDS Episode 100K Baselines (Preserved: Weighted & Unweighted)
    for key, disp in (("rf", "RF Weighted (a=1.0)"), ("xgb", "XGB Weighted (a=1.0)"), ("mlp", "MLP Weighted (a=1.0)")):
        e = wt_eval[key]
        rows.append(
            {
                "Stage": "Stage 2: CICIDS 100K Prior",
                "Model": disp,
                "Budget": "100,000",
                "Seeds": "1 (42)",
                "Accuracy": f"{e['accuracy']:.4f}",
                "Macro_F1": f"{e['macro_f1']:.4f}",
                "Weighted_F1": f"{e['weighted_f1']:.4f}",
                "Binary_Prec": f"{e['binary_precision']:.4f}",
                "Binary_Rec": f"{e['binary_recall']:.4f}",
                "Binary_F1": f"{e['binary_f1']:.4f}",
                "Binary_AP": f"{e['binary_average_precision']:.4f}",
            }
        )
    for key, disp in (("rf", "RF Unweighted (a=0.0)"), ("xgb", "XGB Unweighted (a=0.0)"), ("mlp", "MLP Unweighted (a=0.0)")):
        e = unwt_eval[key]
        rows.append(
            {
                "Stage": "Stage 2: CICIDS 100K Prior",
                "Model": disp,
                "Budget": "100,000",
                "Seeds": "1 (42)",
                "Accuracy": f"{e['accuracy']:.4f}",
                "Macro_F1": f"{e['macro_f1']:.4f}",
                "Weighted_F1": f"{e['weighted_f1']:.4f}",
                "Binary_Prec": f"{e['binary_precision']:.4f}",
                "Binary_Rec": f"{e['binary_recall']:.4f}",
                "Binary_F1": f"{e['binary_f1']:.4f}",
                "Binary_AP": f"{e['binary_average_precision']:.4f}",
            }
        )
    breaks.add(len(rows) - 1)

    # Stage 3: Intermediate Fixed-Prefix Scaled Baselines + XGB 500K Threshold Study
    for key, disp, b_str in (
        ("rf", "RF Fixed-Prefix (a=0.5)", "500,000"),
        ("xgb", "XGB Fixed-Prefix (a=0.5)", "300,000"),
        ("mlp", "MLP Fixed-Prefix (a=0.25)", "300,000"),
    ):
        fs = fixed_sum[(key, "test")]
        rows.append(
            {
                "Stage": "Stage 3: CICIDS Fixed-Prefix",
                "Model": disp,
                "Budget": b_str,
                "Seeds": "3 (s42 data)",
                "Accuracy": fs["accuracy_fmt"],
                "Macro_F1": fs["macro_f1_fmt"],
                "Weighted_F1": fs["weighted_f1_fmt"],
                "Binary_Prec": fs["binary_precision_fmt"],
                "Binary_Rec": fs["binary_recall_fmt"],
                "Binary_F1": fs["binary_f1_fmt"],
                "Binary_AP": fs["binary_average_precision_fmt"],
            }
        )
    rows.append(
        {
            "Stage": "Stage 3: CICIDS Fixed-Prefix",
            "Model": "XGB Fixed-Prefix (a=0.5, tau*=0.54)",
            "Budget": "500,000",
            "Seeds": "1 (42)",
            "Accuracy": f"{xgb500_eval['accuracy']:.4f}",
            "Macro_F1": f"{xgb500_eval['macro_f1']:.4f}",
            "Weighted_F1": f"{xgb500_eval['weighted_f1']:.4f}",
            "Binary_Prec": f"{xgb500_t['test']['tuned']['binary_precision']:.4f}",
            "Binary_Rec": f"{xgb500_t['test']['tuned']['binary_recall']:.4f}",
            "Binary_F1": f"{xgb500_t['test']['tuned']['binary_f1']:.4f}",
            "Binary_AP": f"{xgb500_eval['binary_average_precision']:.4f}",
        }
    )
    breaks.add(len(rows) - 1)

    # Stage 4: MAIN CICIDS BASELINES (Genuine 3-Seed Independent Sampling Across All 2,659 Graphs)
    for key, disp, b_str in (
        ("rf", "RF Indep-Sample (a=0.5) [MAIN]", "500,000"),
        ("xgb", "XGB Indep-Sample (a=0.5) [MAIN]", "300,000"),
        ("mlp", "MLP Indep-Sample (a=0.25) [MAIN]", "300,000"),
    ):
        ins = indep_sum[(key, "test")]
        rows.append(
            {
                "Stage": "Stage 4: CICIDS Main (Indep.)",
                "Model": disp,
                "Budget": b_str,
                "Seeds": "3 (42,43,44)",
                "Accuracy": ins["accuracy_fmt"],
                "Macro_F1": ins["macro_f1_fmt"],
                "Weighted_F1": ins["weighted_f1_fmt"],
                "Binary_Prec": ins["binary_precision_fmt"],
                "Binary_Rec": ins["binary_recall_fmt"],
                "Binary_F1": ins["binary_f1_fmt"],
                "Binary_AP": ins["binary_average_precision_fmt"],
            }
        )
    breaks.add(len(rows) - 1)

    # Stage 5: Reference GNNs (Member 3)
    rows.extend(
        [
            {
                "Stage": "Stage 5: CICIDS GNN Ref.",
                "Model": "E-GraphSAGE (mean, inv_sqrt)",
                "Budget": "13,295,000",
                "Seeds": "3 (0,1,2)",
                "Accuracy": "0.9825",
                "Macro_F1": "0.6510 +/- 0.0040",
                "Weighted_F1": "0.9833",
                "Binary_Prec": "N/A",
                "Binary_Rec": "N/A",
                "Binary_F1": "0.9390 +/- 0.0140",
                "Binary_AP": "N/A",
            },
            {
                "Stage": "Stage 5: CICIDS GNN Ref.",
                "Model": "E-GraphSAGE+Attn (inv_sqrt)",
                "Budget": "13,295,000",
                "Seeds": "3 (0,1,2)",
                "Accuracy": "0.9813",
                "Macro_F1": "0.6720 +/- 0.0110",
                "Weighted_F1": "0.9825",
                "Binary_Prec": "N/A",
                "Binary_Rec": "N/A",
                "Binary_F1": "0.9310 +/- 0.0120",
                "Binary_AP": "N/A",
            },
        ]
    )
    return rows, breaks


def _build_ieee_section_tex() -> str:
    return r"""\section{Part 2: Flow-Based Baselines, Calibration, and Evaluation}
\label{sec:part2}

This section evaluates non-graph tabular baselines---Random Forest (RF), XGBoost, and a PyTorch Multilayer Perceptron (MLP)---using the exact same 39 standardized NetFlow features, episode-aware chronological partitions, and shared evaluation harness (\texttt{src/eval/metrics.py}) as the GNN models. Across all experiments, model selection, tempered class weighting ($\alpha$), training budgets, and operating probability thresholds ($\tau^*$) were frozen strictly on validation data prior to single-shot held-out test evaluation.

\subsection{Experimental Progression and Sampling Correction}
\label{subsec:part2_progression}

\subsubsection{Earlier Experimental Stages (UNSW-NB15 and CICIDS 100K)}
In the Checkpoint~II UNSW-NB15 benchmark ($1{,}670{,}000$ training / $235{,}000$ validation / $475{,}000$ test flows across 10 classes), full-budget tree ensembles already outperformed or matched graph models on multiclass Macro F1 (XGBoost $0.6506$, RF $0.6136$, MLP $0.5237$ vs.\ E-GraphSAGE $0.5110 \pm 0.0030$). On Shiyi's corrected CICIDS-2018 episode split ($13{,}295{,}000$ train / $1{,}710{,}000$ val / $4{,}475{,}000$ test flows across 15 classes spanning 2,659 / 342 / 895 graphs), initial 100K-flow baselines exposed a severe binary precision collapse under full inverse-frequency weighting ($\alpha=1.0$): RF, XGBoost, and MLP achieved high Binary Average Precision ($0.8578$--$0.9449$) and high Attack Recall ($0.9145$--$0.9793$), yet produced $942{,}294$--$1{,}758{,}987$ false alarms out of $4{,}056{,}177$ benign test flows (Binary Precision $0.1891$--$0.2890$; Binary F1 $0.3170$--$0.4392$). Training unweighted ($\alpha=0.0$) at 100K restored Binary F1 ($0.8334$--$0.9470$) at the expense of lower multiclass Macro F1 ($0.3992$--$0.5471$).

\subsubsection{Root Cause of Weighted Collapse and DataLoader Sampling Bias}
Inspection of validation probabilities proved two distinct artifacts:
\begin{enumerate}
\item \textbf{Threshold-Cutoff Mismatch under $\alpha=1.0$}: Full balanced weights pushed $P(\text{Attack}) = 1 - P(\text{Benign}) \ge 0.5069$ (RF), $0.5962$ (XGBoost), and $0.6804$ (MLP) on more than $25\%$ of benign validation flows, placing the default $0.50$ cutoff inside the benign tail despite strong ranking separation.
\item \textbf{Multi-Seed Wiring and Chronological Prefix Bias}: Auditing \texttt{train\_\{rf,xgb,mlp\}.py} revealed that \texttt{DataLoader} originally defaulted to \texttt{seed=42} regardless of the CLI seed, explaining why XGBoost (\texttt{hist}, \texttt{subsample=1.0}) reported $0.0000$ std across seeds 42--44 in the fixed-sample sweep. Even after wiring \texttt{seed=args.seed}, sequential streaming of sorted graphs (\texttt{train\_graph\_00000..02658.npz}) deterministically exhausts major-class budgets on the earliest chronological graphs (\texttt{len(idx) <= needed}), sharing $277{,}012/280{,}800$ ($98.65\%$) quantized 300K rows between seeds 42 and 43.
\end{enumerate}

Drawing three genuinely independent per-class stratified replicates across all 2,659 training graphs (\texttt{seeds 42, 43, 44}) reduced pairwise sample overlap to $2.47\%$ ($300\text{K}$) and $3.87\%$ ($500\text{K}$), yielded six distinct sample SHA-256 digests, and removed chronological prefix bias.

\subsection{Consolidated Results Across Experimental Stages}
\label{subsec:part2_consolidated}

Table~\ref{tab:part2_consolidated} summarizes the complete experimental progression on held-out test sets, preserving UNSW-NB15 and the earlier 100K/fixed-prefix CICIDS stages alongside the new independent-sampling 3-seed CICIDS baselines as our primary tabular benchmark. Fig.~\ref{fig:part2_fixed_vs_indep} contrasts fixed-prefix variance against true independent-sampling stability.

\input{tables/consolidated_results_table.tex}

\begin{figure*}[t]
\centering
\includegraphics[width=0.90\textwidth]{figures/v2_fig1_fixed_vs_independent_replicates.png}
\caption{Fixed-sample RNG variance vs.\ genuine independent-sampling three-seed replicates across all 2,659 training graphs on the 4.475M CICIDS held-out test set.}
\label{fig:part2_fixed_vs_indep}
\end{figure*}

Under full-episode independent sampling (Stage~4), every improved baseline using $\le 3.76\%$ of the training set matches or exceeds E-GraphSAGE on both Accuracy and Binary F1: RF ($500\text{K}, \alpha=0.5$) attains $0.6656 \pm 0.0004$ Macro F1 (surpassing E-GraphSAGE mean at $0.6510 \pm 0.0040$ and trailing only E-GraphSAGE+Attention at $0.6720 \pm 0.0110$) alongside $0.9622 \pm 0.0011$ Binary F1 and $0.9710 \pm 0.0001$ Binary AP. XGBoost ($300\text{K}, \alpha=0.5$) achieves $0.6390 \pm 0.0089$ Macro F1 and $0.9560 \pm 0.0124$ Binary F1 (revealing true cross-sample variance), while MLP ($300\text{K}, \alpha=0.25$) achieves $0.6236 \pm 0.0028$ Macro F1 and $0.9531 \pm 0.0026$ Binary F1.

\subsection{Class Weighting, Threshold Calibration, and XGBoost 500K Analysis}
\label{subsec:part2_weighting_xgb500k}

We parameterized inverse-frequency weighting via $w_c = (N / (K \cdot n_c))^\alpha$ over $\alpha \in \{0.0, 0.25, 0.5, 1.0\}$ at 100K on validation (Fig.~\ref{fig:part2_alpha_sweep}). Tempered exponents $\alpha=0.5$ (RF/XGBoost, matching Member~3's \texttt{inverse\_sqrt} scheme) and $\alpha=0.25$ (MLP) eliminated benign false-positive flooding while preserving rare-class sensitivity. Scaling training budgets from 100K to 500K monotonically improved RF validation Macro F1 ($0.5889 \to 0.6059 \to 0.6304$), whereas MLP peaked at 300K ($0.6095 \to 0.5921$ at 500K).

Re-examining the existing fixed-prefix XGBoost 500K ($\alpha=0.5$) checkpoint explained why its untuned test Binary F1 declined from $0.9315$ ($300\text{K}$) to $0.8412$ ($500\text{K}$): under multiclass \texttt{argmax}, $74{,}001/206{,}462$ ($35.84\%$) \texttt{DDOS\_attack-HOIC} test flows shifted to Benign, lowering Binary Recall to $0.7468$ despite higher 15-class Macro F1 ($0.5584$ vs.\ $0.5361$) and Binary AP ($0.9603$ vs.\ $0.9542$). Applying the validation-selected binary threshold $\tau^*=0.54$ strictly separates binary detection from multiclass \texttt{argmax} and recovers $500\text{K}$ test Binary F1 to $0.9576$ (Precision $0.9757$, Recall $0.9402$), slightly behind $300\text{K}$ at $\tau^*=0.60$ ($0.9625$ Binary F1).

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/fig2_weighting_alpha_sweep.png}
\caption{Validation sweep of tempered inverse-frequency weighting exponent $\alpha \in \{0.0, 0.25, 0.5, 1.0\}$ at 100K training flows ($1.71\text{M}$ validation flows).}
\label{fig:part2_alpha_sweep}
\end{figure*}

\subsection{Operational Fixed-FPR Evaluation}
\label{subsec:part2_fpr}

Table~\ref{tab:part2_fpr} reports held-out test performance at strict validation-selected Benign false-positive rate (FPR) budgets of $0.1\%$, $0.5\%$, and $1.0\%$, explicitly separated from multiclass \texttt{argmax} decisions (Fig.~\ref{fig:part2_pr_fpr}). At validation $\text{FPR} \le 0.1\%$, XGBoost ($300\text{K}, \alpha=0.5, \tau=0.5975$) achieves $0.079\%$ test FPR ($3{,}191$ benign false alarms across $4{,}056{,}177$ flows), $93.47\%$ attack recall, $99.19\%$ precision, and $0.9625$ Binary F1 ($8.82\%$ alert rate). By contrast, original $\alpha=1.0$ MLP compressed benign scores against $1.0$, requiring $\tau=1.0000$ at $0.1\%$ FPR ($0.0\%$ recall). Member~3 saved CICIDS E-GraphSAGE probability arrays only on the GPU training server (\texttt{member3/results\_cicids\_episode/README.md}), so GNN threshold sweeps on CICIDS could not be recomputed locally; E-GraphSAGE+Attention's exported \texttt{argmax} test confusion matrix implies $0.663\%$ FPR ($26{,}901$ FP) and $96.54\%$ attack recall.

\input{tables/operational_fpr_ieee.tex}

\begin{figure*}[t]
\centering
\includegraphics[width=0.92\textwidth]{figures/v2_fig2_pr_curves_and_fixed_fpr.png}
\caption{Held-out test Precision-Recall curves and Attack Recall under frozen validation FPR operating budgets ($0.1\%, 0.5\%, 1.0\%$).}
\label{fig:part2_pr_fpr}
\end{figure*}

\subsection{Zero-Shot Cross-Dataset Transfer (\texorpdfstring{CICIDS $\leftrightarrow$ UNSW}{CICIDS <-> UNSW})}
\label{subsec:part2_transfer}

Table~\ref{tab:part2_transfer} evaluates zero-shot binary transfer using source/target \texttt{StandardScaler} mappings and source-validation thresholds without target adaptation. Higher in-domain CICIDS performance did \emph{not} improve cross-network generalization: while MLP Improved ($300\text{K}$) raised CICIDS $\to$ UNSW test AP ($0.0676 \to 0.0945$) and lowered UNSW FPR ($69.95\% \to 13.43\%$), recall fell ($0.8195 \to 0.1845$, Binary F1 $0.1538 \to 0.1280$). Applying CICIDS $\tau^*=0.44$ to RF Improved on UNSW spiked FPR from $0.48\%$ to $47.20\%$, and applying UNSW-validation thresholds ($\tau^* \in [0.88, 0.99]$) to CICIDS reduced attack recall to $1.29\%$--$2.95\%$. Like E-GraphSAGE ($0.020$--$0.158$ transfer F1), cross-domain failure stems from fundamental feature/prior shift across networks rather than split artifacts.

\input{tables/cross_dataset_ieee.tex}

\subsection{Minority-Class Error Patterns and Regime Tradeoffs}
\label{subsec:part2_minority}

Auditing the $15 \times 15$ held-out test confusion matrices (seed 42 fixed-prefix improved models) reveals three consistent bottlenecks (Fig.~\ref{fig:part2_minority}):
\begin{itemize}
\item \textbf{\texttt{Infilteration} ($23{,}157$ test flows)}: Misclassified as Benign on $97.46\%$ (RF 500K), $98.81\%$ (XGB 300K), and $99.94\%$ (MLP 300K) of flows, yielding $\le 0.0143$ tabular F1 vs.\ $0.3801$ for E-GraphSAGE+Attention.
\item \textbf{Three-Way Brute-Force / SlowHTTP Triad}: \texttt{FTP-BruteForce} ($38{,}671$), \texttt{DoS\_attacks-SlowHTTPTest} ($21{,}110$), and \texttt{SSH-Bruteforce} ($18{,}847$) overlap heavily in per-flow NetFlow space; MLP 300K routed $100.0\%$ ($21{,}110/21{,}110$) of \texttt{SlowHTTPTest} to \texttt{FTP-BruteForce}, while RF 500K misclassified $31.20\%$ of \texttt{FTP-BruteForce} into \texttt{SlowHTTPTest} and $31.16\%$ into \texttt{SSH-Bruteforce}.
\item \textbf{Weighting Reduction Regressions}: Lowering MLP weighting to $\alpha=0.25$ boosted \texttt{SSH-Bruteforce} ($0.6649 \to 0.9916$) and \texttt{FTP-BruteForce} ($0.4062 \to 0.7808$) but collapsed \texttt{Brute\_Force\_-Web}, \texttt{SlowHTTPTest}, \texttt{Infilteration}, and \texttt{SQL\_Injection} recall to $0.0000$. By contrast, RF 500K ($\alpha=0.5$) raised \texttt{DoS\_attacks-Slowloris} F1 from $0.4778$ to $0.7556$ while preserving non-zero rare detection (\texttt{Brute\_Force\_-XSS} $0.1889$, \texttt{SQL\_Injection} $0.1759$).
\end{itemize}

\begin{figure*}[t]
\centering
\includegraphics[width=0.88\textwidth]{figures/v2_fig4_minority_per_class_f1_deltas.png}
\caption{Held-out test per-class F1 shifts between improved configurations (seed 42 fixed-prefix) and original weighted 100K baselines.}
\label{fig:part2_minority}
\end{figure*}

\subsection{Integrity Verification and Audit Limitations}
\label{subsec:part2_limitations}

\begin{enumerate}
\item \textbf{Graph Isolation and Quantized Feature Overlap}: All 2,659 train / 342 val / 895 test \texttt{.npz} graphs have zero filename or SHA-256 overlap and use a \texttt{StandardScaler} fit strictly on \texttt{X\_train.npy} ($13{,}299{,}160$ rows). However, $547{,}328 / 4{,}475{,}000$ test flows ($12.23\%$) match one of $167{,}536$ 4-decimal quantized 39-feature training vectors ($99.95\%$ same-label, including $100\%$ of test \texttt{FTP-BruteForce} and \texttt{SlowHTTPTest}). Per \texttt{src/split\_cicids\_episode.py}, exact raw CSV rows were deduplicated via \texttt{SELECT DISTINCT *} before episode chronological splitting; because the raw \texttt{NF-CICIDS2018-v3.csv} timestamps and IPs are not mounted locally, distinct connection timestamps sharing identical 39-feature profiles cannot be separated from near-duplicate protocol bursts.
\item \textbf{Float32 AP Audit Resolution}: Under NumPy~2.x NEP~50 weak scalar promotion, \texttt{1.0 - y\_score[:, 0]} inside \texttt{compute\_proba\_metrics()} preserves PyTorch softmax \texttt{float32} precision ($1{,}262{,}056$ unique scores for weighted MLP $\alpha=1.0$, $\text{AP}=0.91881030$), whereas casting \texttt{.npz} probabilities to \texttt{float64} before subtraction changed PR tie weights by $0.002608$. Recomputation across all 69 saved \texttt{.npz} prediction files in native dtype yielded $0.000\times 10^0$ deterministic error, $0$ confusion-matrix discrepancy, and $0.000\times 10^0$ AP error.
\item \textbf{Remaining Scope Limits}: Operational fixed-FPR curves and per-class confusion tables were computed on the fixed-prefix improved models rather than re-running FPR sweeps on independent-sampling checkpoints, and zero-shot cross-dataset transfer remains unsolved ($F_1 \le 0.1746$) without target-domain adaptation.
\end{enumerate}
"""


def _export_pdf_and_docx(export_dir: Path, md_text: str) -> None:
    html_path = export_dir / "Gokul_Part2_IEEE_Final_Report.html"
    pdf_path = export_dir / "Gokul_Part2_IEEE_Final_Report.pdf"
    docx_path = export_dir / "Gokul_Part2_IEEE_Final_Report.docx"

    html_lines = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        "<title>CS5814 Part 2 Final IEEE Research Report</title>",
        "<style>",
        "@page{size:letter;margin:0.65in;}",
        "body{font-family:'Times New Roman',Georgia,serif;max-width:980px;margin:20px auto;line-height:1.38;color:#111;font-size:11pt;}",
        "h1{font-size:16pt;text-align:center;color:#0f2942;margin-bottom:4px;}",
        "h2{font-size:12.5pt;color:#0f2942;border-bottom:1px solid #cbd5e0;padding-bottom:2px;margin-top:16px;}",
        "h3{font-size:11pt;color:#1a365d;margin-top:12px;}",
        "table{border-collapse:collapse;width:100%;margin:10px 0;font-size:8.5pt;page-break-inside:avoid;}",
        "th,td{border:1px solid #a0aec0;padding:3px 5px;text-align:right;}",
        "th:nth-child(1),td:nth-child(1),th:nth-child(2),td:nth-child(2){text-align:left;}",
        "th{background:#edf2f7;font-weight:bold;}",
        "img{max-width:100%;height:auto;margin:8px 0;border:1px solid #cbd5e0;}",
        "code{font-family:Consolas,monospace;font-size:9pt;background:#f7fafc;padding:1px 3px;}",
        "</style></head><body>",
    ]
    in_table = False
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            cells = [c.strip() for c in s[1:-1].split("|")]
            if all(set(c) <= {"-", ":", " "} for c in cells):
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
            html_lines.append(f"<div style='page-break-inside:avoid;'><img src='{path_part}' alt='{alt}'/><p style='font-size:9pt;'><em>{alt}</em></p></div>")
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
    if not s or (s.startswith("|---") or set(s.replace("|","").replace("-","").replace(":","").strip()) == set()):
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
    parser = argparse.ArgumentParser(description="Build final consolidated table and Gokul's IEEEtran section.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports" / "part2" / "ieee_section")
    parser.add_argument("--export-dir", type=Path, default=None)
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Consolidated Master Table
    c_rows, c_breaks = _build_consolidated_rows()
    _write_csv_and_ieee_table(
        c_rows,
        ["Stage", "Model", "Budget", "Seeds", "Accuracy", "Macro_F1", "Weighted_F1", "Binary_Prec", "Binary_Rec", "Binary_F1", "Binary_AP"],
        ["Stage", "Model", "Train", "Seeds", "Acc.", "Macro F1", "Wtd. F1", "Bin. P", "Bin. R", "Bin. F1", "Bin. AP"],
        tables_dir / "consolidated_results_table.csv",
        tables_dir / "consolidated_results_table.tex",
        "Consolidated Held-Out Test Results Across All Part 2 Stages (UNSW-NB15 475K Test; CICIDS-2018 4.475M Test). Stage~4 Independent-Sampling Replicates Serve as Main CICIDS Tabular Baselines.",
        "tab:part2_consolidated",
        two_column=True,
        group_break_after=c_breaks,
    )

    # 2. Concise Operational FPR IEEE Table
    fpr_json = _load_json(ROOT / "results" / "improvement_study" / "operational_fpr" / "operational_fpr_summary.json")
    keep_fpr_models = {
        "RF Improved (alpha=0.5, 500K)",
        "XGB Improved (alpha=0.5, 300K)",
        "XGB Improved (alpha=0.5, 500K)",
        "MLP Improved (alpha=0.25, 300K)",
        "MLP Weighted Baseline (alpha=1.0, 100K)",
        "E-GraphSAGE+Attention (seed0/summary, full)",
    }
    fpr_rows = [
        {
            "Model": r["model"].replace(" (alpha=0.5, ", " (a=0.5, ").replace(" (alpha=0.25, ", " (a=0.25, ").replace(" (alpha=1.0, ", " (a=1.0, ").replace("Baseline ", "Wt "),
            "Rule": r["operating_point"],
            "Tau": r["frozen_threshold"] if isinstance(r["frozen_threshold"], str) else f"{float(r['frozen_threshold']):.4f}",
            "FPR_Pct": f"{100.0 * r['test_fpr']:.3f}%",
            "Prec": f"{r['test_precision']:.4f}",
            "Rec": f"{r['test_recall']:.4f}",
            "Bin_F1": f"{r['test_f1']:.4f}",
            "FP": f"{int(r['test_fp']):,}",
            "Alert_Pct": f"{100.0 * r['test_alert_rate']:.2f}%",
        }
        for r in fpr_json["rows"]
        if r["model"] in keep_fpr_models and r["operating_point"] in {"multiclass_argmax", "fpr_0.1pct", "fpr_0.5pct"}
    ]
    _write_csv_and_ieee_table(
        fpr_rows,
        ["Model", "Rule", "Tau", "FPR_Pct", "Prec", "Rec", "Bin_F1", "FP", "Alert_Pct"],
        ["Model", "Rule", "Tau*", "Test FPR", "Prec.", "Rec.", "Bin. F1", "Test FP", "Alert %"],
        tables_dir / "operational_fpr_ieee.csv",
        tables_dir / "operational_fpr_ieee.tex",
        "Operational Fixed-FPR Test Evaluation (4.475M Flows, Validation-Frozen Thresholds vs. Argmax).",
        "tab:part2_fpr",
        two_column=True,
    )

    # 3. Concise Cross-Dataset IEEE Table (Test Split Only)
    cd_json = _load_json(ROOT / "results" / "improvement_study" / "cross_dataset_v2" / "cross_dataset_v2_summary.json")
    cd_rows = [
        {
            "Direction": r["direction"],
            "Model": r["regime"].replace(" (alpha=0.5, ", " (a=0.5, ").replace(" (alpha=0.25, ", " (a=0.25, ").replace(", weighted", " wt"),
            "Rule": r["decision_rule"],
            "Tau": str(r["source_val_tau"]),
            "Prec": f"{r['binary_precision']:.4f}",
            "Rec": f"{r['binary_recall']:.4f}",
            "Bin_F1": f"{r['binary_f1']:.4f}",
            "Bin_AP": f"{r['binary_ap']:.4f}",
            "FPR_Pct": f"{100.0 * r['fpr']:.2f}%",
        }
        for r in cd_json["rows"]
        if r["target_split"] == "test"
    ]
    _write_csv_and_ieee_table(
        cd_rows,
        ["Direction", "Model", "Rule", "Tau", "Prec", "Rec", "Bin_F1", "Bin_AP", "FPR_Pct"],
        ["Direction", "Source Model", "Rule", "Src Tau*", "Prec.", "Rec.", "Bin. F1", "Bin. AP", "FPR"],
        tables_dir / "cross_dataset_ieee.csv",
        tables_dir / "cross_dataset_ieee.tex",
        "Zero-Shot Cross-Dataset Held-Out Test Transfer (CICIDS $\\leftrightarrow$ UNSW) with Source Scalers and Source-Validation Thresholds.",
        "tab:part2_transfer",
        two_column=True,
    )

    # 4. Copy supporting verified figures for self-contained IEEEtran compilation
    fig_sources = [
        ROOT / "reports" / "part2" / "improvement_study" / "figures" / "fig2_weighting_alpha_sweep.png",
        ROOT / "reports" / "part2" / "improvement_study_v2" / "v2_figures" / "v2_fig1_fixed_vs_independent_replicates.png",
        ROOT / "reports" / "part2" / "improvement_study_v2" / "v2_figures" / "v2_fig2_pr_curves_and_fixed_fpr.png",
        ROOT / "reports" / "part2" / "improvement_study_v2" / "v2_figures" / "v2_fig4_minority_per_class_f1_deltas.png",
    ]
    for src_f in fig_sources:
        shutil.copy2(src_f, figures_dir / src_f.name)

    # 5. Write pure drop-in section + IEEEtran compilable team harness
    section_tex = _build_ieee_section_tex()
    (out_dir / "gokul_part2_section.tex").write_text(section_tex, encoding="utf-8")

    harness_tex = r"""\documentclass[conference]{IEEEtran}
\IEEEoverridecommandlockouts
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{array}
\usepackage{url}

\begin{document}

\title{Graph-Based Network Intrusion Detection with E-GraphSAGE and Flow Baselines}

\author{\IEEEauthorblockN{CS5814 Project Team (Part 2 Section Compilation Harness)}}

\maketitle

\begin{abstract}
Team IEEEtran compilation harness validating Gokul's Part 2 section (\texttt{gokul\_part2\_section.tex}) without modifying teammates' Part 1 or Part 3 sections.
\end{abstract}

% Part 1 (Dataset Split and Graph Construction) teammate section placeholder
% Part 3 (E-GraphSAGE and LLM Explanations) teammate section placeholder

\input{gokul_part2_section.tex}

\end{document}
"""
    (out_dir / "team_paper_harness_IEEEtran.tex").write_text(harness_tex, encoding="utf-8")

    # 6. Consolidated Markdown report
    md_lines = [
        "# CS5814 Part 2 Final Consolidated Results & IEEE Submission Summary",
        "",
        "## 1. Consolidated Held-Out Test Results Across All Stages",
        "Note: **Stage 4 (Independent-Sampling 3-Seed Replicates across all 2,659 CICIDS training graphs)** represents the **main CICIDS tabular baselines**. Stages 1–3 preserve UNSW-NB15, earlier 100K weighted/unweighted CICIDS, and intermediate fixed-prefix scaling baselines.",
        "",
        "| Stage | Model | Train Budget | Seeds | Accuracy | Macro F1 | Weighted F1 | Binary Prec | Binary Rec | Binary F1 | Binary AP |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in c_rows:
        md_lines.append(
            f"| {r['Stage']} | {r['Model']} | {r['Budget']} | {r['Seeds']} | {r['Accuracy']} | {r['Macro_F1']} | {r['Weighted_F1']} | {r['Binary_Prec']} | {r['Binary_Rec']} | {r['Binary_F1']} | {r['Binary_AP']} |"
        )
    md_lines.extend(
        [
            "",
            "## 2. Key Technical Findings & Audit Highlights",
            "- **Sampling Bug Fix & Bias Removal**: Passing `seed=args.seed` to `DataLoader` alone left `98.65%` row overlap (`277,012/280,800`) because `DataLoader` sequentially drained early graphs. True uniform stratified sampling across all 2,659 graphs (`2.47%` / `3.87%` replicate overlap) elevated RF to **`0.6656 +/- 0.0004` Macro F1** and **`0.9622 +/- 0.0011` Binary F1**, XGBoost to **`0.6390 +/- 0.0089` Macro F1**, and MLP to **`0.6236 +/- 0.0028` Macro F1**.",
            "- **Class Weighting & XGBoost 500K**: Tempered weighting (`alpha=0.5` RF/XGB, `alpha=0.25` MLP) fixed the `alpha=1.0` precision collapse (`0.1891–0.2890`). XGBoost 500K improved Macro F1 (`0.5584`) and Binary AP (`0.9603`), while `tau*=0.54` recovered Binary F1 from `0.8412` (HOIC false negatives) to `0.9576`.",
            "- **Operational Fixed FPR**: At `val FPR <= 0.1%`, `XGBoost 300K (tau=0.5975)` achieved `0.079%` test FPR, `99.19%` precision, `93.47%` recall, and **`0.9625` Binary F1**. Member 3's CICIDS E-GraphSAGE probability arrays reside on the training server only (`member3/results_cicids_episode/README.md`).",
            "- **Zero-Shot Transfer & Minority Errors**: Improved in-domain CICIDS models do not generalize zero-shot to UNSW (`Bin F1 <= 0.1280`), and source thresholds fail under domain shift. `Infilteration` (`91.5%–99.9%` predicted Benign) and the `FTP-BruteForce / SlowHTTPTest / SSH-Bruteforce` confusion triad remain key tabular limitations.",
            "- **Verification & Audit**: `547,328 / 4,475,000` test flows (`12.23%`) match quantized 39-feature train vectors (`SELECT DISTINCT *` deduplicated full raw CSV rows before episode splitting; raw CSV not local). All **69** `.npz` artifacts match reported deterministic, confusion, and native NumPy 2.x NEP 50 `float32` AP metrics to **`0.000e+00`**.",
            "",
            "![Fixed vs Independent Replicates](figures/v2_fig1_fixed_vs_independent_replicates.png)",
            "![Weighting Alpha Sweep](figures/fig2_weighting_alpha_sweep.png)",
            "![PR Curves and Fixed FPR](figures/v2_fig2_pr_curves_and_fixed_fpr.png)",
            "![Minority Class Deltas](figures/v2_fig4_minority_per_class_f1_deltas.png)",
        ]
    )
    md_text = "\n".join(md_lines) + "\n"
    (out_dir / "CONSOLIDATED_PART2_FINAL_REPORT.md").write_text(md_text, encoding="utf-8")

    if args.export_dir is not None:
        exp: Path = args.export_dir
        exp.mkdir(parents=True, exist_ok=True)
        for sub in ("tables", "figures"):
            dst = exp / sub
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(out_dir / sub, dst)
        for fname in ("gokul_part2_section.tex", "team_paper_harness_IEEEtran.tex", "CONSOLIDATED_PART2_FINAL_REPORT.md"):
            shutil.copy2(out_dir / fname, exp / fname)
        _export_pdf_and_docx(exp, md_text)
        print(f"Exported final IEEE submission deliverables to {exp}")

    print(f"Generated final IEEE submission under {out_dir}")


if __name__ == "__main__":
    main()
