# CS5814 Part 2 Final Consolidated Results & IEEE Submission Summary

## 1. Consolidated Held-Out Test Results Across All Stages
Note: **Stage 4 (Independent-Sampling 3-Seed Replicates across all 2,659 CICIDS training graphs)** represents the **main CICIDS tabular baselines**. Stages 1–3 preserve UNSW-NB15, earlier 100K weighted/unweighted CICIDS, and intermediate fixed-prefix scaling baselines.

| Stage | Model | Train Budget | Seeds | Accuracy | Macro F1 | Weighted F1 | Binary Prec | Binary Rec | Binary F1 | Binary AP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Stage 1: UNSW (10-cls) | Random Forest (full, wt) | 1,670,000 | 1 (42) | 0.9726 | 0.6136 | 0.9765 | 0.9115 | 0.9991 | 0.9533 | 0.9783 |
| Stage 1: UNSW (10-cls) | XGBoost (full, wt) | 1,670,000 | 1 (42) | 0.9747 | 0.6506 | 0.9787 | 0.9137 | 0.9997 | 0.9548 | 0.9498 |
| Stage 1: UNSW (10-cls) | PyTorch MLP (full, wt) | 1,670,000 | 1 (42) | 0.9650 | 0.5237 | 0.9704 | 0.8636 | 0.9986 | 0.9262 | 0.9356 |
| Stage 1: UNSW (10-cls) | E-GraphSAGE (inv_sqrt) | 1,670,000 | 3 (0,1,2) | 0.9690 | 0.5110 +/- 0.0030 | 0.9710 | N/A | N/A | 0.9530 | N/A |
| Stage 2: CICIDS 100K Prior | RF Weighted (a=1.0) | 100,000 | 1 (42) | 0.7720 | 0.5590 | 0.8591 | 0.2890 | 0.9145 | 0.4392 | 0.8578 |
| Stage 2: CICIDS 100K Prior | XGB Weighted (a=1.0) | 100,000 | 1 (42) | 0.7432 | 0.5093 | 0.8419 | 0.2683 | 0.9572 | 0.4191 | 0.9435 |
| Stage 2: CICIDS 100K Prior | MLP Weighted (a=1.0) | 100,000 | 1 (42) | 0.5966 | 0.4531 | 0.7280 | 0.1891 | 0.9793 | 0.3170 | 0.9449 |
| Stage 2: CICIDS 100K Prior | RF Unweighted (a=0.0) | 100,000 | 1 (42) | 0.9757 | 0.5471 | 0.9727 | 0.9851 | 0.8543 | 0.9151 | 0.9524 |
| Stage 2: CICIDS 100K Prior | XGB Unweighted (a=0.0) | 100,000 | 1 (42) | 0.9612 | 0.3992 | 0.9556 | 0.9805 | 0.7246 | 0.8334 | 0.9484 |
| Stage 2: CICIDS 100K Prior | MLP Unweighted (a=0.0) | 100,000 | 1 (42) | 0.9851 | 0.4809 | 0.9806 | 0.9830 | 0.9136 | 0.9470 | 0.9529 |
| Stage 3: CICIDS Fixed-Prefix | RF Fixed-Prefix (a=0.5) | 500,000 | 3 (s42 data) | 0.9819 +/- 0.0002 | 0.6026 +/- 0.0035 | 0.9798 +/- 0.0003 | 0.9794 +/- 0.0011 | 0.9192 +/- 0.0040 | 0.9484 +/- 0.0016 | 0.9627 +/- 0.0002 |
| Stage 3: CICIDS Fixed-Prefix | XGB Fixed-Prefix (a=0.5) | 300,000 | 3 (s42 data) | 0.9812 +/- 0.0000 | 0.5361 +/- 0.0000 | 0.9771 +/- 0.0000 | 0.9816 +/- 0.0000 | 0.8862 +/- 0.0000 | 0.9315 +/- 0.0000 | 0.9542 +/- 0.0000 |
| Stage 3: CICIDS Fixed-Prefix | MLP Fixed-Prefix (a=0.25) | 300,000 | 3 (s42 data) | 0.9862 +/- 0.0008 | 0.5449 +/- 0.0384 | 0.9816 +/- 0.0010 | 0.9883 +/- 0.0040 | 0.9198 +/- 0.0042 | 0.9528 +/- 0.0035 | 0.9554 +/- 0.0011 |
| Stage 3: CICIDS Fixed-Prefix | XGB Fixed-Prefix (a=0.5, tau*=0.54) | 500,000 | 1 (42) | 0.9653 | 0.5584 | 0.9616 | 0.9757 | 0.9402 | 0.9576 | 0.9603 |
| Stage 4: CICIDS Main (Indep.) | RF Indep-Sample (a=0.5) [MAIN] | 500,000 | 3 (42,43,44) | 0.9880 +/- 0.0002 | 0.6656 +/- 0.0004 | 0.9857 +/- 0.0002 | 0.9793 +/- 0.0004 | 0.9457 +/- 0.0026 | 0.9622 +/- 0.0011 | 0.9710 +/- 0.0001 |
| Stage 4: CICIDS Main (Indep.) | XGB Indep-Sample (a=0.5) [MAIN] | 300,000 | 3 (42,43,44) | 0.9867 +/- 0.0022 | 0.6390 +/- 0.0089 | 0.9846 +/- 0.0024 | 0.9778 +/- 0.0011 | 0.9353 +/- 0.0241 | 0.9560 +/- 0.0124 | 0.9686 +/- 0.0008 |
| Stage 4: CICIDS Main (Indep.) | MLP Indep-Sample (a=0.25) [MAIN] | 300,000 | 3 (42,43,44) | 0.9864 +/- 0.0003 | 0.6236 +/- 0.0028 | 0.9832 +/- 0.0003 | 0.9832 +/- 0.0009 | 0.9248 +/- 0.0047 | 0.9531 +/- 0.0026 | 0.9659 +/- 0.0011 |
| Stage 5: CICIDS GNN Ref. | E-GraphSAGE (mean, inv_sqrt) | 13,295,000 | 3 (0,1,2) | 0.9825 | 0.6510 +/- 0.0040 | 0.9833 | N/A | N/A | 0.9390 +/- 0.0140 | N/A |
| Stage 5: CICIDS GNN Ref. | E-GraphSAGE+Attn (inv_sqrt) | 13,295,000 | 3 (0,1,2) | 0.9813 | 0.6720 +/- 0.0110 | 0.9825 | N/A | N/A | 0.9310 +/- 0.0120 | N/A |

## 2. Key Technical Findings & Audit Highlights
- **Sampling Bug Fix & Bias Removal**: Passing `seed=args.seed` to `DataLoader` alone left `98.65%` row overlap (`277,012/280,800`) because `DataLoader` sequentially drained early graphs. True uniform stratified sampling across all 2,659 graphs (`2.47%` / `3.87%` replicate overlap) elevated RF to **`0.6656 +/- 0.0004` Macro F1** and **`0.9622 +/- 0.0011` Binary F1**, XGBoost to **`0.6390 +/- 0.0089` Macro F1**, and MLP to **`0.6236 +/- 0.0028` Macro F1**.
- **Class Weighting & XGBoost 500K**: Tempered weighting (`alpha=0.5` RF/XGB, `alpha=0.25` MLP) fixed the `alpha=1.0` precision collapse (`0.1891–0.2890`). XGBoost 500K improved Macro F1 (`0.5584`) and Binary AP (`0.9603`), while `tau*=0.54` recovered Binary F1 from `0.8412` (HOIC false negatives) to `0.9576`.
- **Operational Fixed FPR**: At `val FPR <= 0.1%`, `XGBoost 300K (tau=0.5975)` achieved `0.079%` test FPR, `99.19%` precision, `93.47%` recall, and **`0.9625` Binary F1**. Member 3's CICIDS E-GraphSAGE probability arrays reside on the training server only (`member3/results_cicids_episode/README.md`).
- **Zero-Shot Transfer & Minority Errors**: Improved in-domain CICIDS models do not generalize zero-shot to UNSW (`Bin F1 <= 0.1280`), and source thresholds fail under domain shift. `Infilteration` (`91.5%–99.9%` predicted Benign) and the `FTP-BruteForce / SlowHTTPTest / SSH-Bruteforce` confusion triad remain key tabular limitations.
- **Verification & Audit**: `547,328 / 4,475,000` test flows (`12.23%`) match quantized 39-feature train vectors (`SELECT DISTINCT *` deduplicated full raw CSV rows before episode splitting; raw CSV not local). All **69** `.npz` artifacts match reported deterministic, confusion, and native NumPy 2.x NEP 50 `float32` AP metrics to **`0.000e+00`**.

![Fixed vs Independent Replicates](figures/v2_fig1_fixed_vs_independent_replicates.png)
![Weighting Alpha Sweep](figures/fig2_weighting_alpha_sweep.png)
![PR Curves and Fixed FPR](figures/v2_fig2_pr_curves_and_fixed_fpr.png)
![Minority Class Deltas](figures/v2_fig4_minority_per_class_f1_deltas.png)
