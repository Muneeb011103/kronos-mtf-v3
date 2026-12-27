# Experiment Plan — Kronos-MTF FYP

See [BASELINE_EXPERIMENT_PLAN.md](BASELINE_EXPERIMENT_PLAN.md) for full details of hardware, task definition, chronological purged splits, E0–E6 matrix, seeds, evaluation metrics, statistical significance protocol, and trading simulation assumptions.

## Summary of Executed Runs

- **Data:** Binance Spot `BTCUSDT` & `ETHUSDT` 5m OHLCVA (`2024-03-01` → `2026-12-20` UTC), causally aggregated to `1h`, `2h`, `1d`. Forecast horizon `2024-07-01` → `2026-12-19` UTC (100% post-June-2024 Kronos pretraining cutoff).
- **Split:** `15,153 train / 3,247 val / 3,248 test` non-overlapping hourly observations per asset.
- **Baselines:** `E0a` Zero-return, `E0b` Ridge (causal tabular features), `E0c` Ridge (Kronos-MTF embeddings), `E1` Original `Kronos-small` (OHLCVA), `E1b` Original `Kronos-small` (OHLC-only), `E2` Corrected `Kronos-small` (Fixes B+C+E + sample trajectories).
- **Proposed & Comparative ANNs (3 seeds: 42, 123, 2026):** `E3` Single-TF 5m ANN, `E4` MTF Concatenation ANN, `E5` Kronos-MTF Adaptive Fusion (per-branch gate), `E5b` Kronos-MTF Adaptive Fusion (joint-context gate), `E5_tuned_selected` (validation-only sweep best config), `E6a` Cross-Timeframe Attention, `E6b` Disagreement-Feature Adaptive Fusion.
- **Ablations (3 seeds each):** `5m`, `1h`, `2h`, `1d`, `Concat 5m+1h`, `Concat 5m+1h+2h`, `Concat all 4`, `Adaptive 5m+1h`, `Adaptive 5m+1h+2h`, `Adaptive all 4`.
