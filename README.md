<div align="center">

![Kronos-MTF v3 — Causal Multi-Timeframe Financial Foundation Model](assets/kronos_hero.jpg)

# Kronos-MTF v3

**Causal Multi-Timeframe AI Model Training Upgrade for Crypto Forecasting**

[![PyTorch](https://img.shields.io/badge/-PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/)
[![Transformers](https://img.shields.io/badge/-Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Base Paper](https://img.shields.io/badge/arXiv-2508.02739-B31B1B?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2508.02739)
[![Upstream Repo](https://img.shields.io/badge/Upstream-shiyu--coder%2FKronos-181717?style=flat-square&logo=github&logoColor=white)](https://github.com/shiyu-coder/Kronos)
[![Python](https://img.shields.io/badge/-Python%203.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)

</div>

> Built on top of **Kronos: A Foundation Model for the Language of Financial Markets** (`arXiv:2508.02739`) by **Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang, and Jian Li** (Tsinghua University) — pretrained on 12B+ K-line records across 45 global exchanges.

---

## System Architecture & Audited Scoreboard

![Kronos-MTF v3 Architecture and Audited Scoreboard](assets/kronos_v3_architecture.png)

---

## Headline Results (Untouched Test Set: Aug 6 – Dec 19, 2026)

Evaluated on **`6,492` moving hours** (`3,247` BTC + `3,245` ETH; `5m-lag` has `6,493`). Every split starts **July 1, 2024** (after Kronos's June 2024 pretraining cutoff). Zero test-set weight tuning or peeking.

| Version / Model | Trainable Params | BTC Right | ETH Right | **0-Delay Avg** | **5-Min Delay** | Spearman IC | AUC | vs Coin Flip (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| *Coin flip baseline* | 0 | 50.0% | 50.0% | *50.00%* | *50.00%* | *0.0000* | *0.5000* | — |
| *Always guess DOWN* | 0 | 51.03% | 50.29% | *50.66%* | *50.66%* | — | — | — |
| Old v1 Main (`E5`, 4-TF, Huber) | 693K | 48.81% | 50.20% | `49.51%` | `49.36%` | −0.0030 | 0.4977 | Worse than random |
| Old v1 Joint (`E5b`, 4-TF, Huber) | 759K | 51.68% | 49.55% | `50.62%` | `50.65%` | +0.0134 | 0.5067 | Not proven |
| Bug-Fixed Base (`E2`, 5m, `bs=32`) | 0 *(24.7M frz)* | 51.56% | 50.02% | `50.79%` | `50.56%` | +0.0274 | 0.5167 | Not proven |
| **Original Kronos-small (`E1`, 5m, `bs=64`)** | 0 *(24.7M frz)* | **52.39%** | 50.85% | **`51.62%`** | `50.76%` | +0.0198 | 0.5151 | BTC only (`0.0069`) |
| V2 Best Single (`V2_C_refit`, Small 7-TF) | 193K | 51.74% | 51.83% | `51.79%` | `52.60%` | +0.0416 | 0.5245 | `0.0040` |
| V2 Best Blend (`V2_ENS_kronos_only`) | 194K | 51.62% | 52.14% | `51.88%` | `52.16%` | +0.0328 | 0.5214 | `0.0026` |
| V3 Best Base Neural (`CorrXAttn`, full) | **425,334** | 51.80% | 52.30% | **`52.05%`** | **`52.50%`** | +0.0417 | 0.5282 | **`0.0010`** |
| V3 Best Linear (`LogReg 7-TF`) | **5,825** | 51.37% | **52.97%** | **`52.17%`** | **`52.69%`** | **`+0.0469`** (`2.37×`) | **`0.5294`** | **`0.00049`** |
| V3 Best Small Single (`FiLM + greedy1`) | **193,917** | 51.80% | 52.63% | **`52.22%`** | **`52.69%`** | **`+0.0466`** (`2.36×`) | 0.5266 | **`0.00037`** |
| **V3 CHAMPION (`V3_ENS_small_plus_base`)** | *4 heads (max 425K; sum 1.20M)* | **52.29%** | **52.63%** | **`52.46%` (3,406)** | **`53.12%` (3,449)** | **`+0.0450`** (`2.28×`) | 0.5282 | **`0.000075`** |

### Paired Statistical Significance (McNemar — `V3_ENS_small_plus_base`)
- vs **Old v1 `E5` (`49.51%`)**: `+192` right hours (**`p = 0.000539`**)
- vs **Bug-Fixed Base `E2` (`50.79%`)**: `+109` right hours (**`p = 0.0315`**)
- vs **Original Base `E1` at 5-minute delay (`50.76%`)**: `+153` right hours (**`p = 0.00285`**)
- vs **Always guess DOWN (`50.66%`)**: **`p = 0.00368`**
- *(Honesty note: vs `E1` at 0-delay alone, `+55` hours / `p = 0.2893` is positive but not yet `p < 0.05` on `6,492` hours.)*

> **Trading Fee Disclaimer:** Top-10% confidence calls generate **`+3.06` to `+4.19 bps/hr` gross** — below **`10–30 bps`** round-trip retail taker fees. This is a reproducible **academic forecasting & ML engineering result**, not a live retail trading bot.

---

## Visual Evidence

### Full Progression: V1 → Base → V2 → V3 (0-Delay & 5-Min Delay)
![Full Journey V1 to V3](02_charts/08_full_journey_v1_to_v3.png)

### ~2.3× Signal Power (RankIC) & Rally vs. Crash Regime Stability
![Signal Power and Crash Split](02_charts/09_v3_small_vs_base_and_stability.png)

### Learned 7-Timeframe Weights & 4-Hour Mean-Reversion Calibration
![Gate Weights and Mean Reversion](02_charts/10_v3_gate_weights_and_mean_reversion.png)

---

## What Changed (Engineering & Architecture Upgrades)

1. **5 Upstream Kronos Software Bugs Fixed (`05_source_code/kronos/corrected_kronos.py`)**
   - Removed CSV normalization leakage (`1.0548 → 0.0`)
   - Fixed inverted padding mask (PR #428: `828.58 → 0.0`)
   - Fixed `top_k` / `top_p` sampling crashes & 1-window crash (`−5 → 0`)
   - Added encode-once tokenization (**`5.53×–5.62×` faster**)
2. **Huber Regression → Binary Direction `BCE` Loss**
   - Old `v1 E5` predicted tiny `~$15` nudges on `$71,722` BTC (`49.51%`). Switching to `BCE` + causal `pos_weight` (`0.98543` refit) lifted 4-fold purged CV by **`+1.16 pp`** on identical frozen vectors.
3. **Causal 7-Timeframe Multi-Backbone Architecture**
   - Both **`Kronos-small` (`24.7M`, `d=512`)** and **`Kronos-base` (`102.3M`, `d=832` — largest open-source Kronos)** stay **frozen** to preserve pretrained knowledge.
   - Lightweight specialists (`GatedFiLM` + `CorrTransformer` + `LinearSkip` with per-asset `asset_skip_bias`) fuse **`5m, 15m, 30m, 1h, 2h, 4h, 1d`**, **108 causal features** (order-flow / taker buy ratio, VWAP, realized vol, autocorrelation, cross-TF agreement, BTC↔ETH spreads), **28d `s1stats`**, and **28d `greedy1`** next-candle guesses.
   - Strict `bar_end_utc <= forecast_time_utc` alignment; `10×` future-spike leakage tests confirm **`0.0` change**.
4. **4 V3 Training Fixes**
   - Proper `AdamW` param groups (`wd=0.0` on norms, biases, embeddings, scalars)
   - `EMA = 0.995` (~1 epoch window instead of noisy short-window averaging)
   - 2-epoch `LinearLR` warmup before cosine decay
   - Train-only `pos_weight` + per-asset skip bias inside `sigmoid(skip_scale)`
5. **Key Research Surprise**
   - A heavily regularized **`5,825`-param linear probe** on `Kronos-base` (`52.17%`, `AUC 0.5294`, `IC +0.0469`) nearly matched a **`425K`-param Cross-Attention Transformer** (`52.05%`), showing how strongly low-SNR financial data rewards bias control and regularization.

---

## Repository Layout

```text
kronos-mtf-v3/
├── assets/                          # LinkedIn/GitHub architecture diagram
├── 01_docs_and_viva_guide/          # Full architecture diff, sanity audit, V1/V2/V3 docs
├── 02_charts/                       # All 10 publication-grade evaluation charts
├── 03_best_model_checkpoints/       # Champion members + greedy + linear .pt checkpoints
├── 04_results_and_predictions/      # JSON CV/test outputs + BTC/ETH test prediction CSVs
├── 05_source_code/                  # Corrected Kronos, V1/V2/V3 models, data, training, tests
└── 06_repro_and_verify/             # Chart generator & package verification script
```

## Quick Verification

```bash
pip install -r 05_source_code/requirements-research.txt
python 06_repro_and_verify/verify_package.py
```

Leakage & alignment tests live in `05_source_code/tests/` (`test_data_leakage.py`, `test_timeframe_alignment.py`, `test_target_alignment.py`, `test_v2_pipeline.py`, `test_v3_pipeline.py`).

## Citation

If you build on this work, please cite the original Kronos paper:

```bibtex
@article{shi2025kronos,
  title={Kronos: A Foundation Model for the Language of Financial Markets},
  author={Shi, Yu and Fu, Zongliang and Chen, Shuo and Zhao, Bohan and Xu, Wei and Zhang, Changshui and Li, Jian},
  journal={arXiv preprint arXiv:2508.02739},
  year={2025}
}
```
