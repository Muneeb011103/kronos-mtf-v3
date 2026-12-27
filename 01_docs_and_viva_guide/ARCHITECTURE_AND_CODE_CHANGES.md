# Architecture & Code Changes Blueprint (`V1 -> V2 -> V3`)

> Companion technical blueprint for examiners and engineers who want **every exact architecture diagram, function change, hyperparameter change, and tensor shape** across all three versions of Kronos-MTF.

---

## 1. End-to-End Evolution Flowchart

```mermaid
flowchart LR
    E1["E1: Official Kronos-small\n24.7M frozen | 5m only\n12-step rollout\n51.62% AVG | 50.76% 5m-lag\nIC +0.0198"]
    V1["V1 [E5]: Old MTF\n4 TFs (5m,1h,2h,1d)\n693K | Huber loss | d=256\n49.51% AVG | 49.36% 5m-lag\nIC -0.0030"]
    V2["V2: Direction-First\n7 TFs (+15m,30m,4h) | BCE\n193K-279K | wd on ALL\n51.88% AVG | 52.60% 5m-lag\nIC +0.0416"]
    V3["V3 CHAMPION\n4-Model Blend (Small+Base)\nAdamW groups + EMA 0.995\nLR warmup + pos_weight\n52.46% AVG | 53.12% 5m-lag\nIC +0.0450 | p=0.000075"]
    E1 --> V1 --> V2 --> V3
```

---

## 2. Exact Architecture Diagrams for Every Selected V3 Model

### 2A. Champion Ensemble: `V3_ENS_small_plus_base` (`52.46%` AVG, `53.12%` 5m-lag)

```mermaid
flowchart TD
    IN["Closed Candles at Forecast Hour t\nBTCUSDT / ETHUSDT\n7 TFs: 5m(256), 15m(128), 30m(128),\n1h(128), 2h(96), 4h(96), 1d(90)"]
    IN --> KS["Frozen NeoQuasar/Kronos-small\n24,741,376 params | 8 layers | d=512"]
    IN --> KB["Frozen NeoQuasar/Kronos-base\n102,310,592 params | 12 layers | d=832"]
    IN --> TAB["108 Causal Market Features\n+ 28 s1stats + 28 greedy1"]

    KS --> M1["Member 1 (25% weight)\nV3_S_film_7TF_kronos_refit\nGatedFiLM | 192,545 params\nInputs: 7x512 + 28 s1stats"]
    KS & TAB --> M2["Member 2 (25% weight)\nV3_S_corr_xattn_7TF_full_refit\nCorrTransformer | 279,734 params\nInputs: 7x512 + 164 aux"]
    KB --> M3["Member 3 (25% weight)\nV3_B_film_7TF_kronos_refit\nGatedFiLM | 302,305 params\nInputs: 7x832 + 28 s1stats"]
    KB & TAB --> M4["Member 4 (25% weight)\nV3_B_corr_xattn_7TF_full_refit\nCorrTransformer | 425,334 params\nInputs: 7x832 + 164 aux"]

    M1 & M2 & M3 & M4 --> AVG["Equal-Weight Probability Mean\np_ens = 0.25*(p1 + p2 + p3 + p4)\nFrozen pre-test (ZERO weight tuning!)"]
    AVG --> DEC["Decision Rule:\np_ens >= 0.50 -> UP\np_ens <  0.50 -> DOWN"]
```

- **Max single-model trainable params:** `425,334` (`< 1M` proposal budget!)
- **Sum across all 4 independent specialists:** `192,545 + 279,734 + 302,305 + 425,334 = 1,199,918` trainable weights (each trained separately, 5 seeds averaged per model: `42, 123, 2026, 777, 999`).

### 2B. `KronosMTFv3GatedFiLM` (Exact Layer & Shape Flow — BUG-FIXED vs Earlier Diagram!)

Used by:
- `V3_S_film_7TF_kronos_refit` (`192,545` params, `d_in=512`, `n_tab=28` = `s1stats` only)
- `V3_S_film_7TF_greedy_refit` (`193,917` params, `d_in=512`, `n_tab=56` = `28 s1stats + 28 greedy1`, **Best Single Neural Model: `52.22%`!**)
- `V3_B_film_7TF_kronos_refit` (`302,305` params, `d_in=832`, `n_tab=28` = `s1stats` only)
- `V3_B_film_7TF_greedy_refit` (`303,677` params, `d_in=832`, `n_tab=56`)
- `V3_S_film_514_full_refit` (`147,781` params, 5 TFs) / `V3_B_film_514_full_refit` (`226,181` params, 5 TFs)

```mermaid
flowchart TD
    T7["7 Timeframes [B, d_in]\nd_in=512 (small) or 832 (base)"] --> BP["7x BottleneckProj (d_in -> 48)\nTrain GaussNoise(0.10) -> FeatureDropout(0.275)\nLinear -> LayerNorm -> SiLU -> Dropout(0.55)"]
    BP --> Z["z_stack [B, 7, 48]"]
    Z --> COS["pairwise_cosine_corr\nsim_flat [B, 21] (NO duplicate raw corr!)"]
    Z --> ZM["z_mean [B, 48]"]
    Z --> BL["SHARED branch_logits\nLinear(48 -> 1) -> [B, 7]\n(same weights+bias on all 7 TFs!)"]

    AUX["aux tab [B, n_tab]\n28 s1stats (+28 greedy1, +108 market if enabled)"] --> TE["tab_enc: cat(tab, asset_emb[4])\nDropout(0.275)->Linear(n_tab+4->48)->LN->SiLU->Drop(0.55)"]
    AID["asset_id\n0=BTC, 1=ETH"] --> AE["asset_emb Embedding(2, 4)\nwd = 0.0"] --> TE

    ZM & TE & COS --> GT["Adaptive Gate: [B, 117] -> Linear(24)->SiLU->Drop(0.275)->Linear(7)->Softmax"]
    GT & Z --> FT["Weighted Fusion fused_tf [B, 48]"]
    TE --> FL["FiLM: Linear(48 -> 96) -> gamma, beta\nfused_tf*(1+0.5*tanh(gamma)) + 0.5*beta"]
    FL & FT --> MOD["Modulated [B, 48]"]

    MOD & TE & COS & BL --> FN["cat -> [B, 124] -> fusion_norm (LN)"]
    FN --> HM["head_mlp: Linear(124->48)->LN->SiLU->Drop(0.55)"]
    HM --> DO["dir_out Linear(48->1) -> logit_nn"]
    HM --> RO["ret_out Linear(48->1) -> aux_ret\n(train loss only: 0.05*Huber(delta=1))"]

    T7 & AUX --> SK["raw_cat = Drop(0.55)(cat(7 TFs, aux))\nskip_val = skip_logit(raw_tot->1, bias=False)\n         + asset_skip_bias[BTC/ETH]"]
    SK & DO --> OUT["logit = logit_nn + sigmoid(skip_scale) * skip_val\nprob_up = sigmoid(logit)"]
```

> **Code-accuracy correction caught in our audit:** In `kronos_mtf_v3.py` lines 142–146, `asset_skip_bias` is added **inside `skip_val`**, meaning it **is multiplied by `sigmoid(skip_scale)`** (`~0.46` after training). Earlier diagrams accidentally drew it outside `sigmoid(skip_scale)`.

### 2C. `KronosMTFv3CorrTransformer` (Exact Layer & Shape Flow)

Used by:
- `V3_S_corr_xattn_7TF_full_refit` (`279,734` params, `d_in=512`, `n_tab=164`)
- `V3_B_corr_xattn_7TF_full_refit` (`425,334` params, `d_in=832`, `n_tab=164`)

```mermaid
flowchart TD
    T7["7 Timeframes [B, d_in]"] --> P7["7x BottleneckProj(d_in -> 64)\nnoise=0.10, feat_drop=0.275, drop=0.55"]
    AUX["164 aux features\n(108 market + 28 s1stats + 28 greedy1)"] --> PA["tab_proj: BottleneckProj(168 -> 64)\nnoise=0.05, feat_drop=0.1925, drop=0.385"]
    AID["asset_id"] --> AE["asset_emb Embedding(2,4)"] --> PA

    P7 & PA --> X["x = stack(8 tokens) + tf_embed [1, 8, 64]\n(tf_embed gets wd=0.0!)"]
    X --> CM["Cosine Corr Matrix [B, 8, 8]\n(computed AFTER adding tf_embed, BEFORE norm1!)"]
    X --> LN1["norm1 (LayerNorm 64) -> qkv Linear(64->192)\n4 heads, head_dim=16"]
    LN1 & CM --> AT["attn = QK^T / 4 + corr_bias_scale[h]*corr_mat\nSoftmax -> Drop(0.55) -> V -> out_proj + Residual"]
    AT --> FFN["norm2 -> FFN(64->128->SiLU->Drop->64->Drop) + Residual"]
    FFN --> PL["pool_score Linear(64->1) -> Softmax over 8 tokens\n(returned weights[:, :7] = TF share; rest = regime token)"]
    PL --> HN["head_norm -> dir_out & ret_out (aux only)"]
    T7 & AUX --> SK["skip_val = skip_logit(raw_tot->1, bias=False)\n         + asset_skip_bias[BTC/ETH]"]
    HN & SK --> OUT["logit = logit_nn + sigmoid(skip_scale) * skip_val\nprob_up = sigmoid(logit)"]
```

### 2D. `V3_B_logreg_7TF_refit` (`5,825` params — Best Linear Model & Highest Single-Model AUC/IC!)

```mermaid
flowchart LR
    K["Frozen Kronos-base (102.3M)\n7 TFs x 832 = 5,824 dims\n(NO market features, NO s1stats, NO greedy1!)"] --> SC["StandardScaler (fit on train+val)\nClip [-6, +6]"]
    SC --> LG["Balanced L2 Logistic Regression (GPU L-BFGS)\n5,824 weights + 1 bias = 5,825 params\nC = 5e-5 (L2 lambda = 20,000)\npos_weight = 0.98543 | max_iter=80 strong_wolfe"]
    LG --> OUT["prob_up = sigmoid(X @ w + b)\n52.17% AVG | 52.69% 5m-lag\nAUC 0.5294 | IC +0.0469"]
```

---

## 3. Exact Parameter & Hyperparameter Comparison (`V1 -> V2 -> V3`)

| Dimension | Old V1 (`E5`) | V2 (`GatedFiLM` / `CorrTransformer`) | V3 (`GatedFiLM` / `CorrTransformer` / `LogReg`) |
|---|---|---|---|
| **Backbone** | `Kronos-small` (24.7M, `d=512`) | `Kronos-small` (24.7M, `d=512`) | **`Kronos-small` (24.7M) + `Kronos-base` (102.3M, `d=832`)** |
| **Timeframes** | 4 (`5m, 1h, 2h, 1d`) | 7 (`5m, 15m, 30m, 1h, 2h, 4h, 1d`) | 7 (`5m, 15m, 30m, 1h, 2h, 4h, 1d`) |
| **`s1stats` (entropy/conf)** | None | 5 TFs (missing `2h`, `1d`) = 20 dims | **All 7 TFs = 28 dims** |
| **`greedy1` (next-bar OHLC)** | None | None | **All 7 TFs = 28 dims** |
| **Tabular / order-flow** | None (in E5) | 108 causal features (`288`-bar `rv_24h`) | Same 108 causal features (0 NaNs) |
| **Duplicate raw cosine sim** | None | Yes (in V2 aux inputs) | **Removed (`use_raw_corr=False`)** |
| **Primary Loss** | Huber regression (`δ=0.01`) | Label-smoothed BCE (`0.04`) + `0.05` Huber | **Balanced `pos_weight` BCE (`0.04`) + `0.05` Huber + `0.15` branch BCE (FiLM)** |
| **Early Stopping Metric** | Val Huber loss | Val unweighted BCE (`patience=9`) | Val unweighted BCE on **EMA weights** (`patience=9`); refit uses rounded CV `avg_best_ep` |
| **Projection / Hidden Dim** | `256` | `48` (FiLM) / `64` (XAttn) | `48` (FiLM) / `64` (XAttn) |
| **Dropout / Gauss Noise** | `0.1` / `0.0` | `0.55` / `0.10` | `0.55` / `0.10` (+ `FeatureDropout 0.275`) |
| **`AdamW` Weight Decay** | `1e-4` (on all params) | `0.4` (**BUG: on norms/biases/scalars!**) | **`0.4` (small) / `0.5` (base) ONLY on 2D weights; `0.0` on norms, biases, embeddings, `skip_scale`, `corr_bias_scale`** |
| **LR Schedule** | `ReduceLROnPlateau` / Cosine | Cosine (NO warmup) | **2-epoch `LinearLR(0.1→1.0)` warmup → `CosineAnnealingLR(eta_min=0.05*lr)`** |
| **Learning Rate / Batch** | `1e-3` / `64–128` | `6e-4` / `256` | `6e-4` (Small FiLM), `5e-4` (Small XAttn, Base FiLM), `4e-4` (Base XAttn) / `bs=256` |
| **EMA Decay** | None | `0.92` (**BUG: ~12 batches!**) | **`0.995` with ramp-up `min(0.995, (1+s)/(10+s))` (~1 full epoch!)** |
| **Skip Bias** | None | Global `skip_logit` bias | **`skip_logit(bias=False) + asset_skip_bias[BTC/ETH]` (inside `sigmoid(skip_scale)`)** |
| **Training Set** | Per-asset (`15,153` rows) | Joint BTC+ETH (`30,306` / `36,800` refit) | Joint BTC+ETH (`30,306` / `36,800` refit) |
| **Seeds Averaged** | 3 (`42, 123, 2026`) | 3–5 | **5 (`42, 123, 2026, 777, 999`)** |
| **Trainable Params** | `693,253` | `193,475` / `278,884` | `5,825` (LogReg) / `192,545–425,334` (each neural model) |

---

## 4. Exact Code Files & Key Functions Changed

- **`kronos_mtf_v3.py`**:
  - `KronosMTFv3GatedFiLM` (replaces global skip bias with `skip_logit(bias=False)` + zero-init `asset_skip_bias = Embedding(n_assets, 1)`, `skip_scale` init `0.0` so `sigmoid(0) = 0.5`).
  - `KronosMTFv3CorrTransformer` (adds `asset_emb = Embedding(n_assets, 4)` onto `tab_proj` + `asset_skip_bias`).
  - `build_adamw_param_groups(model, weight_decay)` (splits parameters: `p.ndim < 2` or name containing `"bias"`, `"norm"`, `"emb"`, `"skip_scale"`, `"corr_bias_scale"` → `wd = 0.0`).
- **`train_mtf_v3.py`**:
  - `load_v3_bundle(backbone, include_test)` (loads `small` or `base`, concatenates all 7 `s1stats` = 28 dims + all 7 `greedy1` = 28 dims + 108 tabular features).
  - `gpu_logreg_balanced_cv(...)` (GPU L-BFGS balanced L2 logistic regression).
  - `train_v3_fold(...)` (wires `build_adamw_param_groups`, `LinearLR`+`CosineAnnealingLR` via `SequentialLR`, `ema_decay=0.995` ramp-up, strictly train-computed `pos_weight = n_neg/n_pos`, `clip_grad_norm_(1.0)`).
  - `main_cv()` (4 purged expanding folds, zero test peeking) and `main_final()` (frozen pre-test specs, 5 seeds, saves `seed=42` `.pt` + 5-seed CSVs + `final_test_results_v3.json`).
- **`extract_features_v3.py`**:
  - Part 1: fills missing `Kronos-small` `s1stats_{2h,1d}.npy` and saves 1-step greedy decoded next-bar OHLC signals `greedy1_{tf}.npy` (`[pred_ret_close, pred_ret_body, pred_range, pred_vol_z]`) for all 7 TFs.
  - Part 2: extracts frozen `Kronos-base` (`102,310,592` params, 12 layers, `d_model=832`, 16 heads) `emb_{tf}_last.npy`, `s1stats_{tf}.npy`, `greedy1_{tf}.npy` across all 7 TFs.
- **`build_datasets_v2.py` / `extract_features_v2.py` / `kronos_mtf_v2.py` / `corrected_kronos.py`**: preserved and reused cleanly (see `05_source_code/`).
