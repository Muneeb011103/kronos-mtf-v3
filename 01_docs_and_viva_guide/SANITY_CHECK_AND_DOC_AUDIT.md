# Complete Sanity Check & Markdown Documentation Audit

**Audit Date:** 2026-12-27
**Scope:** Audited **every `.md` file** in `D:\kronons ann` (excluding `external/Kronos/` and `.pytest_cache/`) against the **actual live Python code, `.pt` checkpoints, Parquet datasets, JSON results, and prediction CSVs**.

---

## 1. Real Issues Caught & Fixed in Our Audit

| # | Where Found | Issue / Gap Caught | Fix Applied in This Package |
|---|---|---|---|
| **1** | `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` (top banner) | Claimed **`2.4×`** stronger signal correlation (IC) for the champion blend. Actual: `0.0450 / 0.0198 =` **`2.28×`** (`V3_S_greedy = 2.36×`, `V3_B_logreg = 2.37×`). | Corrected to **`2.28×`** (champion blend) / **`2.37×`** (`V3_B_logreg_7TF_refit`). |
| **2** | `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` (Diagram B & C) | Drew `asset_skip_bias` added **outside** `sigmoid(skip_scale)`. Actual code (`kronos_mtf_v3.py:142–146, 250–255`) adds `asset_skip_bias` **inside `skip_val`**, so it IS multiplied by `sigmoid(skip_scale)` (`~0.46`). | Fixed Mermaid Diagrams B & C in both `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` and `ARCHITECTURE_AND_CODE_CHANGES.md`. |
| **3** | `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` (Missing Diagrams) | Did NOT list the **4 exact member names/weights** of `V3_ENS_small_plus_base`, did NOT include a **`V3_ENS` ensemble diagram**, did NOT diagram **`V3_B_logreg_7TF_refit` (`5,825` params, top single AUC/IC!)**, and did NOT mention the **sum of params across 4 members (`1,199,918`)** vs **max single model (`425,334`)**. | Added Diagrams A–D in `ARCHITECTURE_AND_CODE_CHANGES.md` & full member table + worked arithmetic in `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md`. |
| **4** | `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` (Missing Technical Details) | Missing exact dataset split dates (`train`/`val`/`test`), exact `pos_weight` (`0.98543` refit / `0.98149` train-only), exact `v2_feature_cols` (`108` features grouped), exact `|corr_bias_scale|` (`0.0090–0.0145`, NOT `0.011–0.013`), exact `seed=42` vs 5-seed CSV distinction, and **concrete numerical real BTC hour walkthroughs**. | Added all exact tables + 3 real BTC worked examples (correct bounce, correct drop, honest wrong call) + exact 12-hour Dec 19, 2026 comparison! |
| **5** | `research/reports/guide_charts/09_v3_small_vs_base_and_stability.png` | Right panel **hardcoded approximate rally/crash numbers** (`49.8/47.9`, `53.8/51.0`, `51.8/51.8`, `51.7/51.9`, `51.5/53.0`) instead of computing them dynamically from CSVs! Exact `2026-10-01` split (`+29.5%` rally / `−43.6%` crash): `E5 = 50.0/48.0`, `E1 = 54.1/51.2`, `V3_S_gr = 50.8/52.5`, `V3_B_XAttn = 50.5/52.7`, **`V3_ENS = 50.5/53.6`**! *(Original file left untouched; fixed here!)* | Re-generated `02_charts/09_v3_small_vs_base_and_stability.png` **100% live from packaged CSVs** (`generate_package_charts.py`) + added **Chart 10** (`10_v3_gate_weights_and_mean_reversion.png`). |
| **6** | `V3_B_logreg_7TF_refit` checkpoint | Missing from `research/models/checkpoints_v3/` because `train_mtf_v3.py` only saved `.pt` files for PyTorch neural heads. | Deterministically re-fit GPU L-BFGS model (`max_abs_diff = 2.98e-8` BTC, `2.97e-8` ETH vs original CSV!) and saved `03_best_model_checkpoints/V3_B_logreg_7TF_refit.pt`. |
| **7** | `ARCHITECTURE_AND_CODE_CHANGES_MERMAID.md` | Referenced in earlier summaries but **not present on disk** in `D:\kronons ann`. | Replaced with a full, code-verified `01_docs_and_viva_guide/ARCHITECTURE_AND_CODE_CHANGES.md` inside this package. |
| **8** | `BTCUSDT` & `ETHUSDT` `mtf_v2_index.parquet` | `df.isna().sum().sum()` returned **`3`** (NOT `0`). | Verified **only `target_log_ret_4h`** has 3 trailing NaNs (final 3 hours where `+4h` exceeds `2026-12-20 00:00`). All **108 input features**, `target_log_ret`, and `target_log_ret_lag5m` have **`0` NaNs**. |
| **9** | `BTCUSDT` overall return wording (`−27.02%` vs `−27.16%`) | `close_t` (`Aug 6 16:00` → `Dec 19 23:00`) = `$64,631.87 → $47,166.00` (`−27.02%`); final target `close_t_plus_1h` (`Dec 20 00:00`) = `$47,076.66` (`−27.16%`). | Clarified both endpoints explicitly. |
| **10** | `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` Diagram B/C `aux` notes | Showed `108+28+28` for `GatedFiLM` generically without stating that `V3_S/B_film_7TF_kronos_refit` only uses `28 s1stats` (`use_tab=False, use_greedy=False`) and `V3_S_film_7TF_greedy_refit` uses `56` (`28+28`). | Explicitly labeled `n_tab` for every model variant! |

---

## 2. Full Inventory of ALL Existing `.md` Files Checked

| Existing File | Era | Status / Verdict |
|---|---|---|
| `FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md` | V3 | **Updated & synced** (all 4 gaps/typos above fixed; both top-level and package copy aligned). |
| `research/reports/V2_IMPROVEMENT_REPORT_PLAIN_ENGLISH.md` | V2 | Accurate for V2 (`51.79%`, `51.88%`, `52.60%` 5m-lag); archived untouched under `historical_v1_v2_docs/` (now superseded by V3). |
| `research/reports/PLAIN_ENGLISH_PROJECT_GUIDE.md` | V1 | Accurate historical v1 audit (`49.51%`, `51.62%`, bug fixes A–E, NO `4h` in v1); archived untouched under `historical_v1_v2_docs/`. |
| `research/reports/FINAL_SUMMARY.md` | V1 | Historical v1 18-line summary (`E5 vs E1` only); archived untouched under `historical_v1_v2_docs/`. |
| `research/docs/RELIABILITY_AUDIT.md` | V1 | Verified accurate for Issues A–E (`1.0548→0`, `828.58→0`, `5.53×–5.62×` encoding speedup); archived. |
| `research/docs/PROJECT_AUDIT.md` | V1 | Verified read-only audit of `MonoTrade v2.0`; archived. |
| `research/docs/EXISTING_ARCHITECTURE.md` | V1 | Verified website topology; archived. |
| `research/docs/EXISTING_MODEL_ANALYSIS.md` | V1 | Verified zero ML models in website; archived. |
| `research/docs/DATA_PIPELINE_ANALYSIS.md` | V1 | Verified Binance contract; archived. |
| `research/docs/BASELINE_EXPERIMENT_PLAN.md` | V1 | Historical E0–E6 plan (`Huber`, 4 TFs); archived (superseded by V2/V3 BCE + 7 TFs). |
| `research/docs/EXPERIMENT_PLAN.md` | V1 | Historical v1 summary; archived. |
| `research/docs/RESEARCH_DECISIONS.md` | V1 | Accurate environment/cutoff/stride decisions; archived. |
| `research/EXECUTION_LOG.md` | V1 | Accurate through 2026-12-21 v1 completion (note: does NOT include V2/V3 runs — documented here & in `ARCHITECTURE_AND_CODE_CHANGES.md`). |
| `research/README.md` | V1 | Historical v1 workspace README (no V2/V3 links); kept untouched in `research/`; superseded here by package `README.md`. |
| `research/src/integration/README.md` | V1 | Historical FastAPI integration doc; note `prediction_service.py` still defaults to v1 `E5_mtf_adaptive`! |

---

## 3. Verified Quantitative Sanity Checks (Run Directly on Disk!)

- **Checkpoints (`9/9` in `research/models/checkpoints_v3/`, `5` copied + `1` deterministic LogReg reproduced in package):**
  - **All load with `strict=True`**; **`0` NaNs / `0` Infs** in every model weight AND every `StandardScaler` array (`tf_sc`, `t_mu`, `t_sd`).
  - `sig(skip_scale)` = **`0.443–0.476`** (clean ~46% linear skip + ~54% neural balance!).
  - `asset_skip_bias` = tiny per-asset zero-point adjustments (e.g. `[-0.0004, +0.0022]` to `[+0.0168, -0.0103]`).
  - `corr_bias_scale` = **`|mean_abs| = 0.0090` (Base refit), `0.0093` (Small refit), `0.0145` (Small train-only)** — proves honestly that scalar correlation bias was NOT the main performance driver even with `weight_decay = 0.0`.
- **Ensemble integrity:** `V3_ENS_small_plus_base` CSV == exact mean of 4 member CSVs:
  - `BTCUSDT max_abs_diff = 1.00e-07`
  - `ETHUSDT max_abs_diff = 8.25e-08`
- **Deterministic LogReg reproduction (`V3_B_logreg_7TF_refit.pt`):**
  - `BTCUSDT max_abs_diff = 2.98e-08`
  - `ETHUSDT max_abs_diff = 2.97e-08`
- **Exact statistical checks (`n = 6,492` moving hours at 0-delay; `6,493` at 5m-lag):**
  - `V3_ENS_small_plus_base` vs `50.0%` coin flip: `3,406 / 6,492 = 52.46%` (**`p = 0.000075`**)
  - vs Always-DOWN (`50.66%`): **`p = 0.00368`**
  - vs Old v1 `E5` (`3,214 / 6,492 = 49.51%`): **`+192 hrs`, `p = 0.000539`**
  - vs Bug-fixed Base `E2` (`3,297 / 6,492 = 50.79%`): **`+109 hrs`, `p = 0.0315`**
  - vs Original Base `E1` at **5-min delay** (`3,449 / 6,493 = 53.12%` vs `3,296 / 6,493 = 50.76%`): **`+153 hrs`, `p = 0.00285`**
  - vs Original Base `E1` at **0-min delay** (`3,351 / 6,492 = 51.62%`): **`+55 hrs`, `p = 0.2893`** *(honestly NOT `p < 0.05` on 6,492 hrs at 0-delay alone!)*
- **Real learned behavior (NOT lucky noise!):** On BTC test moving hours (`3,247` hrs), `V3_ENS_small_plus_base` predicted UP **`84.2%`** of the time in the bottom 20% of the 4h range (where BTC actually rose **`51.7%`**) and predicted UP only **`22.2%`** (`77.8%` DOWN!) in the top 20% of the 4h range (where BTC actually rose only **`45.7%`** — **`54.3%` DOWN!**).
  - That also explains honestly why `V3_ENS` averaged `54.7%` UP on BTC / `57.3%` UP on ETH during a falling market: it buys stretched 4h dips!

---

## 4. Honest Remaining Limitations (Tell Examiners Proudly!)
1. **Fees still exceed gross edge:** `+3.06` to `+4.19 bps/hr` gross (top-10% confidence slice) < typical `10–30 bps` round-trip retail taker fees.
2. **Legacy `prediction_service.py` NOT updated:** Still defaults to v1 `E5_mtf_adaptive` and is left untouched in `research/src/integration/`.
3. **Seed snapshots:** Neural `.pt` checkpoints store `seed=42` weights; the archived CSVs average all **5 seeds (`42, 123, 2026, 777, 999`)**. Re-training all 5 seeds uses `train_mtf_v3.py --phase final` (takes ~13 min on RTX 4060).
4. **Raw 1.8 GB feature/HF caches not duplicated** inside this compact package (`research/cache/features`, `research/cache/features_base`, `research/cache/hf`). All scripts and summaries are included.
