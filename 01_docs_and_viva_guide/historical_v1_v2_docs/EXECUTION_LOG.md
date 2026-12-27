# Kronos-MTF Research Execution Log

---

## 2026-12-21 16:42–16:47 +05:00 — Phase 1: Project Audit & Environment Setup
- **Action:** Inspected `D:\kronons ann` and `D:\Desktop-001\trading webstie 2.0` (STRICTLY read-only).
- **Proposal read:** `D:\kronons ann\ann_assign_3_krones_proposal.docx` (extracted 9,920 chars, all tables and references).
- **Hardware verified:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM, 7,746 MiB free, Driver 591.74, CUDA 13.1). Disk D: ~76.7 GB free.
- **Python env:** `C:\Users\monee\miniconda3\envs\unsloth_env\python.exe` (Python 3.12.13, `torch 2.10.0+cu130`, CUDA=True).
- **Network verified:** `data-api.binance.vision/api/v3/ping` → 200; `api.github.com/repos/shiyu-coder/Kronos` → 200.
- **Kronos cloned:** `research/external/Kronos` pinned at `67b630e67f6a18c9e9be918d9b4337c960db1e9a`.
- **Key finding (trading website):** Zero ML/Kronos prediction models exist in `trading webstie 2.0`; 4 reusable public Binance Spot market-data implementations exist (`barFetcher.js`, `marketData.ts`, `BinanceAPI.js`, `public-crypto.ts`). Zero files modified in `trading webstie 2.0`.
- **Key finding (Kronos upstream):** PR #428 (`key_padding_mask`) is OPEN/unmerged. Commit `79d6d40` (PR #227) fixed normalization leakage ONLY in `finetune/dataset.py`, NOT in `finetune_csv/finetune_base_model.py`. All 5 proposal reliability issues verified present in source inspection (pending runtime reproduction tests).
- **Docs created:** `PROJECT_AUDIT.md`, `EXISTING_ARCHITECTURE.md`, `EXISTING_MODEL_ANALYSIS.md`, `DATA_PIPELINE_ANALYSIS.md`, `BASELINE_EXPERIMENT_PLAN.md`, `RESEARCH_DECISIONS.md`.
- **Status:** Installing missing research packages into `unsloth_env` (`task-62`); next: check Kronos pretraining cutoff, download Kronos-small & tokenizer, collect Binance historical data.

## 2026-12-21 16:47–16:56 +05:00 — Phases 3, 4, 5, 6 Completed
- **Pretraining cutoff verified (arXiv:2508.02739v1):** *"The pre-training data for Kronos extends up to June 2024."* Selected download `2024-03-01` → `2026-12-20` UTC (warmup Mar–Jun 2024; 100% of Train/Val/Test start `2024-07-01` UTC, strictly post-cutoff).
- **Binance data collected:** BTCUSDT & ETHUSDT 5m Spot klines: 294,913 raw bars each (589,826 total), **0 missing candles, 0 duplicates, 0 NaNs, 0 invalid OHLC, 0 zero-volume, 100.0% grid coverage**.
- **Derived causal HTFs (UTC boundaries):** 24,576 `1h`, 12,288 `2h`, 1,024 `1d` complete bars each (dropped 1 trailing incomplete bucket each).
- **Pandas 3.0 timestamp unit bug caught & fixed:** Pandas 3.0 defaults `datetime64` to non-ns units; updated `collect_binance.py`, `build_datasets.py`, tests, and regenerated HTF `open_time_ms`/`close_time_ms`.
- **Purged chronological split:** 21,648 aligned hourly observations/symbol → `train=15,153`, `val=3,247`, `test=3,248`, `purged=0`.
- **Kronos-small loaded & verified:** Tokenizer `3,958,042` params (15.84 MB), Predictor `24,741,376` params (98.98 MB, `n_layers=8, d_model=512, n_heads=8, ff_dim=1024`). GPU pilot: `bs=32 seq=256` encode+decode_s1 = `105.6 ms/batch`, `312.9 MB` VRAM.
- **Reliability audit (all 5 issues reproduced & fixed):** Results saved to `results/correctness/reliability_audit_results.json` and documented in `docs/RELIABILITY_AUDIT.md`. Issue E encoding speedup: `5.62×` at `sc=10`, `5.53×` at `sc=20`, `max_abs_diff=0.0`.
- **Parameter counts verified (< 1M trainable each):** E3 `231,169` | E4 `428,545` | E5 `693,253` | E5b `759,173` | E6a `957,442` | E6b `764,681`.
- **Pytest suite:** **18/18 PASSED** in 7.15s.
- **Architecture diagram generated:** `results/figures/00_kronos_mtf_architecture.png`.
- **Running:** Frozen `Kronos-small` embedding extraction (`extract_features.py`, `task-145`) for BTCUSDT & ETHUSDT across `5m`, `1h`, `2h`, `1d`.

## 2026-12-21 16:59–17:43 +05:00 — Feature Extraction & E0, E3–E6, Ablations, Tuning Completed
- **Frozen embeddings extracted (`extract_features.py`):** 173,184 windows (`21,648 × 4 TFs × 2 assets`, `last` & `mean` pooled) in **3m11s**, peak VRAM **425 MB**.
- **GPU-accelerated `train_mtf.py` completed (31m31s, exit 0)** across both BTCUSDT & ETHUSDT:
  - BTCUSDT: Zero-ret `MAE=0.003232, RMSE=0.005464`; `E0c Ridge-Kronos` `MAE=0.003234, DA=50.82%`; `E3 5m-ANN` `MAE=0.003235, DA=50.28%`; `E4 Concat` `MAE=0.003241, DA=50.17%`; `E5 Adaptive` `MAE=0.003241, DA=49.12%`; `E5b Joint` `MAE=0.003234, RMSE=0.005466, DA=51.19%`; `E6a Cross-Attn` `MAE=0.003233, RMSE=0.005466, DA=50.38%`; `E6b Disag` `MAE=0.003237, DA=49.79%`; `ABL_adapt_5m_1h` `DA=51.24%`; `ABL_1d_only` `MAE=0.003233, RMSE=0.005465, DA=51.09%`; `E5_tuned_selected` (`dropout=0.3, wd=1e-3`) `MAE=0.003239, DA=49.56%`.
  - ETHUSDT: Zero-ret `MAE=0.003838, RMSE=0.006486`; `E0c Ridge-Kronos` `MAE=0.003838, RMSE=0.006485, r=+0.0300`; `E3 5m-ANN` `MAE=0.003850, DA=49.84%`; `E4 Concat` `MAE=0.003857, DA=50.77%`; `E5 Adaptive` `MAE=0.003864, DA=50.53%`; `E5b Joint` `MAE=0.003855, DA=50.09%`; `E6a Cross-Attn` `MAE=0.003839, DA=50.56%`; `E6b Disag` `MAE=0.003841, DA=50.55%`; `ABL_adapt_5m_1h` `DA=51.90%`; `ABL_1d_only` `MAE=0.003839, RMSE=0.006486, DA=50.53%`; `E5_tuned_selected` (`dropout=0.3, wd=1e-3`) `MAE=0.003845, DA=50.80%`.
- **Pilot E1 (`Kronos-small`, 64 obs, `bs=64, sc=5`):** `3.88 ts/s`, `2,799 MB` VRAM (`MAE=0.001046, DA=59.38%, r=+0.0929` on initial calm 64-hour slice).
- **Running:** Full test-set (`n=3,248` per asset) `E1`, `E2` (with sample trajectories), and `E1b` (OHLC-only) autoregressive evaluations (`task-187`).

## 2026-12-21 17:43–18:15 +05:00 — Full E1 Baselines Completed & E2/E1b Launched
- **BTCUSDT E1 (Original Kronos-small, n=3,248, `bs=64, sc=5`):** `MAE=0.003750`, `RMSE=0.006479`, `DA=52.39%`, `BalAcc=52.24%`, `Spearman r=+0.0357 (p=0.0422)`, `Pearson r=-0.0428`, `pred_std=0.003256`, `excess_kurtosis=18.10`, `895.2s`, `2,800 MB` VRAM.
- **ETHUSDT E1 (Original Kronos-small, n=3,248, `bs=64, sc=5`):** `MAE=0.004462`, `RMSE=0.007659`, `DA=50.85%`, `BalAcc=50.80%`, `Spearman r=+0.0068 (p=0.700)`, `Pearson r=-0.0424`, `pred_std=0.003804`, `excess_kurtosis=18.53`, `922.4s`, `2,799 MB` VRAM.
- **Fixed cuBLAS OOM/workspace failure in `run_kronos_baselines.py`:** avoided loading duplicate `model_orig` when running `--run-mode e2`; verified `bs=32` smoke test (`3.89 ts/s`, `1,458 MB` VRAM, exit 0).
- **Running:** Full test-set (`n=3,248` each) `E2` Corrected Kronos-small (with sampled trajectories) followed by `E1b` OHLC-only (`task-208`).

## 2026-12-21 19:15–19:18 +05:00 — E2, E1b, Full Analysis, Figures, Reports & Tests Completed
- **BTCUSDT E2 (`bs=32, sc=5`):** `MAE=0.003709`, `RMSE=0.006353`, `DA=51.56%`, `cov80=41.8%`, `cov90=46.1%`, `913.8s`, `1,459 MB` VRAM.
- **ETHUSDT E2 (`bs=32, sc=5`):** `MAE=0.004495`, `RMSE=0.007651`, `DA=50.02%`, `cov80=40.6%`, `cov90=45.4%`, `921.6s`, `1,496 MB` VRAM.
- **BTCUSDT E1b (OHLC-only, `bs=32, sc=5`):** `MAE=0.003679`, `RMSE=0.006355`, `DA=51.49%`, `r=+0.0097`, `883.3s`.
- **ETHUSDT E1b (OHLC-only, `bs=32, sc=5`):** `MAE=0.004445`, `RMSE=0.007654`, `DA=51.03%`, `r=+0.0092`, `885.4s`.
- **Full analysis (`run_full_analysis.py`):** Completed DM HAC tests, moving-block bootstrap CIs, adaptive weight analysis, trading simulations (15 bps/side & 5 bps/side), and `reports/EXPERIMENT_RESULTS.xlsx`.
- **Figures (`generate_figures.py`):** Generated 16 PNGs (300 DPI) under `results/figures/`.
- **Reports (`generate_reports.py`):**
  - `reports/FINAL_KRONOS_MTF_RESEARCH_REPORT.docx` (`4,083.5 KB`)
  - `reports/FINAL_KRONOS_MTF_RESEARCH_REPORT.pdf` (`5,582.8 KB`)
  - `reports/EXPERIMENT_RESULTS.xlsx`
  - `reports/FINAL_SUMMARY.md`
- **Pytest suite:** **21/21 PASSED** in `10.20s`.
- **Preservation confirmed:** `D:\Desktop-001\trading webstie 2.0` untouched (read-only audit only).
- **Status:** ALL PHASES COMPLETE.

## 2026-12-21 19:59–20:05 +05:00 — Beginner-Friendly Complete Report & Trade/Direction Analysis Added
- **Added `src/evaluation/compute_beginner_metrics.py`:** Computed exact right/wrong next-hour direction counts, UP/DOWN hit rates, round-trip trade episodes, winning/losing episode counts, hourly profit factor, and cumulative returns at 0 bps (before fees), 5 bps/side, and 15 bps/side + extracted 3 real historical BTCUSDT worked examples (`detailed_beginner_metrics.json`).
- **Added `src/evaluation/generate_beginner_visuals.py`:** Generated 8 crisp 300-DPI diagrams & trade charts (`B01`–`B08`), visually inspected and fixed all label/overflow/LaTeX-escape glitches.
- **Added `src/evaluation/build_beginner_word_report.py`:** Generated:
  - `reports/KRONOS_MTF_COMPLETE_BEGINNER_FRIENDLY_FYP_REPORT.docx`
  - `reports/KRONOS_MTF_COMPLETE_BEGINNER_FRIENDLY_FYP_REPORT.pdf`
  Includes plain-English glossary, full `E0`–`E6` & `ABL_*` tag decoder, zero-skipping verification checklist, 24 embedded visuals (8 new + 16 experimental), exact trade-by-trade tables, 4 use cases, and step-by-step real-data math walkthrough.
