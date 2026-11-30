# CS5814 Part 2 Addendum V2: Multi-Seed Replicates, Operational FPR, Transfer & Integrity Audit

## 1. Corrected Multi-Seed Reproducibility (Fixed-Sample vs. Independent Sampling)
- **Root Bug Fixed**: `src/baselines/train_{rf,xgb,mlp}.py` previously omitted `seed=args.seed` when constructing `DataLoader`, keeping `self.seed = 42` across seeds 42/43/44. Even after wiring `seed=args.seed`, `DataLoader.load_training()` streams sorted `train_graph_00000..02658.npz` files and takes all edges whenever `len(idx) <= needed`, sharing **277,012 / 280,800 (98.65%)** quantized 300K rows between seeds 42 and 43.
- **Genuine Independent-Sampling Replicates**: Drawing true uniform per-class samples across all 2,659 training graphs (`seeds 42, 43, 44`) reduced 300K/500K pairwise replicate overlap to **2.47%** (`300K`) and **3.87%** (`500K`), with all 6 sample SHA-256 hashes distinct. Furthermore, eliminating `DataLoader`'s chronological prefix bias (which previously exhausted majority-class budgets on early `train_graph_00000..00150` files) boosted all three models dramatically:
  - **RF (`500K, alpha=0.5`, test)**: Macro F1 **`0.6656 +/- 0.0004`** (vs fixed-prefix `0.6026 +/- 0.0035`, surpassing `E-GraphSAGE mean` `0.6510`), Binary F1 **`0.9622 +/- 0.0011`**, AP **`0.9710 +/- 0.0001`**.
  - **XGBoost (`300K, alpha=0.5`, test)**: Macro F1 **`0.6390 +/- 0.0089`** (vs fixed-prefix `0.5361 +/- 0.0000`), Binary F1 **`0.9560 +/- 0.0124`**, AP **`0.9686 +/- 0.0008`** (genuine sampling+seed variance revealed!).
  - **MLP (`300K, alpha=0.25`, test)**: Macro F1 **`0.6236 +/- 0.0028`** (vs fixed-prefix `0.5449 +/- 0.0384`), Binary F1 **`0.9531 +/- 0.0026`**, AP **`0.9659 +/- 0.0011`**.

## 2. XGBoost 500K (`alpha=0.5`) Threshold Evaluation
- Reusing `xgb_500k_alpha_0.5_seed_42`, validation `Macro F1 = 0.5865` vs `0.5543` (300K), while default argmax test `Binary F1` dipped to **`0.8412`** (`Recall = 0.7468`) due to **`74,001 DDOS_attack-HOIC` flows (`35.84%`)** falling back to Benign.
- Freezing validation-selected **`tau* = 0.54`** recovered held-out test Binary F1 to **`0.9576`** (`Prec=0.9757, Rec=0.9402, AP=0.9603`) with higher 15-class `Macro F1` (`0.5584` vs `0.5361`), though **XGB 300K (`tau*=0.60`)** still leads slightly on peak Binary F1 (**`0.9625`** vs `0.9576`) and untuned Binary F1 (`0.9315` vs `0.8412`).

## 3. Operational Fixed-FPR Operating Points (0.1%, 0.5%, 1.0%)
- At strict **val FPR <= 0.1%**, **XGBoost 300K (`alpha=0.5`, `tau=0.5975`)** achieves **`0.079%` test FPR** (`3,191` false alarms out of `4,056,177` Benign flows), **`93.47%` attack recall**, **`99.19%` precision**, and **`0.9625` Binary F1** (`8.82%` alert rate).
- At **val FPR <= 0.5%**, **RF 500K (`tau=0.3078`)** achieves `0.596%` test FPR and `94.66%` recall (`F1=0.9446`), and **MLP 300K (`tau=0.1951`)** reaches `0.323%` test FPR and `92.98%` recall (`F1=0.9483`). By contrast, the original weighted `alpha=1.0` MLP required `tau=1.0000` at 0.1% FPR (`0%` recall).
- **CICIDS GNN Gap**: `member3/predictions/` contains UNSW GNN probability `.npz` files only; CICIDS E-GraphSAGE+Attention has saved `summary_3seeds.txt` and `final_cicids_confusion_test.csv` only (`multiclass_argmax` implies `0.663%` test FPR, `26,901` FP, `96.54%` binary recall, `0.9513` single-run seed confusion Binary F1).

## 4. Zero-Shot Cross-Dataset Transfer (`CICIDS <-> UNSW`)
- **Improved CICIDS models do NOT solve zero-shot cross-dataset transfer**: `MLP Improved (300K)` raised `CICIDS -> UNSW` test AP (`0.0676 -> 0.0945`) and lowered UNSW FPR (`69.95% -> 13.43%`), yet Binary F1 declined (`0.1538 -> 0.1280`) as Attack Recall dropped (`0.8195 -> 0.1845`). `RF Improved` (`AP=0.0393`) and `XGB 300K` (`AP=0.0533`) remained weak; applying `tau*=0.44` to `RF Improved` exploded UNSW FPR to `47.20%`, and `UNSW -> CICIDS` source-validation thresholds (`0.88–0.99`) collapsed CICIDS attack recall to `1.3%–3.0%`.

## 5. Minority-Class & Confusion Matrix Analysis
- Top persistent error mechanisms across 4.475M test flows: (a) **91.5%–99.9% of `Infilteration` (`23,157` flows)** is misclassified as Benign across all improved tabular models; (b) **`FTP-BruteForce` <-> `DoS_attacks-SlowHTTPTest` <-> `SSH-Bruteforce` triad confusion** (`MLP 300K` assigns `100.0%` of `SlowHTTPTest` to `FTP-BruteForce`); (c) reducing `alpha` to `0.25` for MLP dropped `Brute_Force_-Web`, `SlowHTTPTest`, `Infilteration`, and `SQL_Injection` F1 to `0.0` while raising `SSH-Bruteforce` (`0.665 -> 0.992`), `FTP-BruteForce` (`0.406 -> 0.781`), and `Slowloris` (`0.064 -> 0.442`); (d) `RF 500K (alpha=0.5)` raised `Slowloris` F1 (`0.478 -> 0.756`) while keeping `Brute_Force_-XSS` (`0.189`) and `SQL_Injection` (`0.176`) non-zero.

## 6. Deep Feature-Overlap & AP Recomputation Audit
- **Shared Feature Rows (`train ∩ test`)**: **547,328 / 4,475,000 test flows (`12.23%`)** match one of `167,536` 4-decimal quantized train vectors (`547,052` same-label; `475,773` Benign, `71,555` Attack—including 100% of test `FTP-BruteForce` and `DoS_attacks-SlowHTTPTest`). `split_cicids_episode.py` deduplicated raw rows with `SELECT DISTINCT *` and split chronologically by episode date, so repeated NetFlow protocol bursts share identical normalized 39-feature signatures across episodes; raw `NF-CICIDS2018-v3.csv` timestamps/IPs are not mounted on disk (unresolved limitation).
- **Exact `0.002608` AP Delta Solved (`0.0` Error)**: Under **NumPy 2.x NEP 50**, `compute_proba_metrics()` evaluates `1.0 - y_score[:, benign_id]` in **`float32`** when passed PyTorch softmax `float32` probabilities (`1,262,056` unique scores, `AP = 0.9188103021928921`). Casting `predictions.npz` to `float64` before `1.0 - p0` leaves sub-`1e-7` mantissa differences that alter PR-curve tie weights (`AP = 0.9162021724202659`, delta `0.002608`), whereas evaluating `1.0 - p32[:, 0]` directly matches `metrics.json` to **`0.0` across all 16 digits**.

## 7. Final Recommended Configurations
- **Binary Alerting / Tight-FPR Operations**: **XGBoost `300K, alpha=0.5` @ `tau*=0.60` (`val_FPR <= 0.1%`)** -> `0.079%` test FPR, `0.9919` precision, `0.9347` recall, **`0.9625` Binary F1**.
- **Best Multiclass Tabular Baseline**: **Random Forest `500K, alpha=0.5`** -> **`0.6026 +/- 0.0035`** fixed-sample / **`0.6656 +/- 0.0004`** independent-sample test Macro F1, `0.9622 +/- 0.0011` Binary F1, `0.9710 +/- 0.0001` AP (`0.9554` Binary F1 @ `tau*=0.44`).
- **Fastest High-Accuracy Tabular Model**: **PyTorch MLP `300K, alpha=0.25`** -> `0.9864 +/- 0.0003` accuracy, `0.9531 +/- 0.0026` untuned Binary F1 (`>2.5M flows/sec` CPU inference), noting rare-class zeroing below `alpha=0.5`.
- **Best Overall Multiclass Detector**: **E-GraphSAGE + Attention (`13.3M` full graph)** -> **`0.672 +/- 0.011`** Macro F1 via neighborhood aggregation on sparse/stealthy attacks.

![Fixed vs Independent Replicates](v2_figures/v2_fig1_fixed_vs_independent_replicates.png)
![PR Curves and Fixed FPR](v2_figures/v2_fig2_pr_curves_and_fixed_fpr.png)
![Cross Dataset Transfer V2](v2_figures/v2_fig3_cross_dataset_v2_comparison.png)
![Minority Class Deltas](v2_figures/v2_fig4_minority_per_class_f1_deltas.png)
