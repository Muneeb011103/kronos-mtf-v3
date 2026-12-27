# Baseline & Experimental Plan

**Date:** 2026-12-21
**Proposal:** `ann_assign_3_krones_proposal.docx` (*Enhancing Kronos Through Parameter-Efficient Multi-Timeframe Neural Forecasting and Reliability Improvements*, CUI Lahore, Dec 2026)

## Hardware & Runtime Environment

- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (8,188 MiB VRAM, Driver 591.74, CUDA 13.1)
- **Python Environment:** `C:\Users\monee\miniconda3\envs\unsloth_env\python.exe` (Python 3.12.13, PyTorch `2.10.0+cu130`, CUDA available, NumPy `2.4.4`, Pandas `3.0.3`, PyArrow `24.0.0`, HuggingFace Hub `1.19.0`)
- **Disk Free:** ~77 GB on `D:` (all datasets, caches, checkpoints, and outputs stored on `D:`)

## Primary Task Definition

- **Assets:** `BTCUSDT`, `ETHUSDT` (Binance Spot public 5m OHLCV + quote volume as `amount`)
- **Target:** Next 1-hour log return: `r(t) = ln(Close(t + 1h) / Close(t))` (12 × 5m bars ahead)
- **Alignment:** Forecast timestamp `t` is the **close** of the last available 5m candle (UTC). Higher-timeframe bars (`1h`, `2h`, `1d`) enter the input **only if** their UTC close timestamp `<= t` (e.g., at `10:35 UTC`, the latest allowed `1h` bar is `09:00–10:00 UTC`).
- **Partitioning:** Chronological **70% train / 15% validation / 15% test** per asset, with boundary purge removing any sample whose target window overlaps the next split boundary. Validation and test sets placed strictly after Kronos's pretraining cutoff (verified from arXiv:2508.02739).

## Controlled Experiment Matrix (E0–E6)

| ID | Model | Trainable Params | Research Question |
|---|---|---:|---|
| E0a | Zero-return baseline (`r_hat = 0`) | 0 | Trivial benchmark |
| E0b | Ridge Regression (causal OHLCV/return/vol features) | ~linear | Is a neural backbone needed? |
| E1 | Original pretrained `Kronos-small` (`KronosPredictor`) | 0 (frozen 24.7M) | Foundation model baseline |
| E2 | Corrected `Kronos-small` (verified bug fixes) | 0 (frozen 24.7M) | Do reliability fixes alter correctness or forecasts? |
| E3 | Frozen `Kronos-small` + single-TF (5m) ANN head | < 1M | Does a supervised neural head explain gains? |
| E4 | Frozen `Kronos-small` + 4-TF concatenation MLP | < 1M | Does multi-scale context add value? |
| E5 | Frozen `Kronos-small` + 4-TF adaptive fusion (**Kronos-MTF**) | < 1M | Does adaptive weighting beat concatenation? |
| E6a | Cross-timeframe attention fusion | < 1M | Does self-attention over TF tokens beat scalar gating? |
| E6b | Disagreement-feature adaptive fusion | < 1M | Do inter-timeframe disagreement features help? |

## Seeds, Evaluation & Statistical Protocol

- **Seeds:** `42`, `123`, `2026` for primary trainable models (E3, E4, E5, E6) and ablations.
- **Optimization:** AdamW (`lr=1e-3`, `wd=1e-4`), Huber loss, gradient clipping (`max_norm=1.0`), early stopping (`patience=10` on validation Huber loss), `ReduceLROnPlateau` / Cosine schedule, batch size `32`–`128` (head training runs on cached frozen Kronos embeddings).
- **Primary Metrics:** MAE, RMSE, Huber loss on log returns.
- **Secondary Metrics:** Directional accuracy (with explicit zero-return handling), precision/recall/F1 (pos & neg), balanced accuracy, confusion matrix, Pearson & Spearman correlations, prediction bias, residual diagnostics.
- **Uncertainty (E1/E2 sampled trajectories):** 80%/90% empirical interval coverage & mean width.
- **Statistical Significance:** Paired Diebold-Mariano tests (Newey-West HAC variance for 12-step overlap!), moving-block bootstrap 95% CIs on ΔMAE/ΔRMSE, multi-seed mean ± std.
- **Efficiency:** Trainable/total params, disk size, peak VRAM, cold vs warm latency (mean/median/p95), throughput, training time.
- **Trading Simulation (Separate Section):** Validation-tuned threshold, realistic fee + slippage, next-bar execution, non-overlapping 1h holding periods, cumulative return vs buy-and-hold, drawdown, Sharpe, Sortino, profit factor, win rate, turnover, costs.
