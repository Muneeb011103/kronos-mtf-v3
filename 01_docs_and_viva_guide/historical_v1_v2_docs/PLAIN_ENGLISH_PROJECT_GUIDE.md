# Plain-English Project Guide: What We Built, What Changed, and Did It Actually Improve?

> **NEW V2 UPDATE:** We subsequently diagnosed why v1 failed, added **`4h`, `15m`, `30m`** + order-flow/correlation features + direction-first **`GatedFiLM` / `CorrTransformer`** architectures, and **beat Original Kronos** on the untouched test set (`51.65%–51.88%` vs `51.62%` / `50.79%`, **`52.60%` vs `50.76%`** at 5-min delay, **2× higher signal correlation**, **+154 hrs vs old v1 `E5`**). Read the full v2 results here: **[`V2_IMPROVEMENT_REPORT_PLAIN_ENGLISH.md`](file:///D:/kronons%20ann/research/reports/V2_IMPROVEMENT_REPORT_PLAIN_ENGLISH.md)**. The guide below preserves the original **v1 audit**.

> **Who this guide is for:** A student or trader who wants **zero-jargon, straight answers** — no mystery codes like `E5` or `DM_abs` without plain-English meaning, no pretending weak results are great, and clear before-vs-after numbers on real Bitcoin and Ethereum candles.
>
> **Important:** All original reports, models, data, and code were left untouched. This guide sits beside them so you can understand the whole project from start to finish in 10 minutes.

---

## 1. The Short, Honest Verdict (Read This First!)

Think of this project like a **weather forecast contest** for Bitcoin (BTC) and Ethereum (ETH) from **August 6 to December 19, 2026** — **3,248 brand-new hours** (about 4.5 months) that the base AI had never seen before.

Here is the honest report card:

| Question | Plain-English Answer | Score |
|---|---|---|
| **Did we fix real bugs in the original Kronos software?** | **YES.** All 5 bugs from the proposal were real, proven with tests, and fixed (21/21 automated tests pass). The tokenizer step got **5.5×–5.6× faster** when sampling 10–20 paths. | **BIG WIN** |
| **Did we build the proposed Multi-Timeframe neural model cleanly with no future-data cheating?** | **YES.** Real Binance data (589,826 5-min candles), zero gaps, strictly after Kronos's June 2024 training cutoff, and our new neural add-on uses only **~0.23M–0.96M** trainable weights (under the 1M proposal limit). | **DONE WELL** |
| **Did our new model guess UP vs DOWN better than the Original Kronos?** | **NO (mostly worse or tied).** On **Bitcoin**, Original Kronos got **52.4%** right; our main new model got **49.1%** (3-run avg) — *worse than flipping a coin!* Only the smaller **5m + 1h Adaptive** test (`51.2%` BTC, `51.9%` ETH) and **Joint-Gate Adaptive** (`51.2%` BTC) got close or slightly ahead on ETH. | **DID NOT BEAT BASE** |
| **Wait — why did the old report say "14% lower error"?** | **TRAP / ILLUSION.** Our new models learned to play it super safe and guess **almost 0% change** (about **$15** move) every hour, while Original Kronos made bold swings (**$122**). So they looked "14% better than Original Kronos" — **but they were actually slightly WORSE than lazily guessing "$0 change" every single hour!** | **MISLEADING IF UNEXPLAINED** |
| **Could a trader actually make money using these signals after exchange fees?** | **NO.** Every major model lost heavily after realistic fees (0.15% per side = 0.30% round-trip), because trading every hour burns huge fee totals. Even the best "active" model (ETH Disagreement Fusion, `+7.3%`) only took **26 trades** — far too few to trust. | **NOT LIVE-READY** |

**Bottom line:** As a **university ANN engineering & research project**, it succeeded completely — honest, leak-free, tested, bugs fixed, and clearly measured. As a **trading profit machine**, it proved that predicting the *next 1 hour* of BTC/ETH with a frozen pretrained model + small neural head barely beats a coin flip and does **not** survive trading fees.

---

## 2. How the System Actually Works (What It Reads & What It Predicts)

You asked: *"When we gave it 5-minute new candle data vs 5-minute + 4-hour + all timeframes, how many did it get right?"*

Let's clear up **two exact facts** so there is zero confusion:

1. **NO 4-hour (`4h`) candles were used in this project.**
   The original proposal (`ann_assign_3_krones_proposal.docx`) chose **4 timeframes**: **5-minute (`5m`), 1-hour (`1h`), 2-hour (`2h`), and daily (`1d`)**. So whenever you see "all 4 timeframes," it means **5m + 1h + 2h + 1d** (built cleanly from the same Binance 5m candles).
2. **It predicts 1 HOUR ahead, NOT 5 minutes ahead.**
   - **Original Kronos (5m only):** We hand it the last **256 five-minute candles** (~21 hours 20 minutes of history). It generates **12 future 5-minute candles** (= 1 full hour forward). We check the closing price **1 hour later**: did it go UP or DOWN, and by what %?
   - **Our New Multi-Timeframe Models:** At the exact same top-of-the-hour timestamp (example: `10:00 UTC`), we hand the frozen Kronos brain **only already-closed candles** from:
     - Last **256** five-minute candles (**21 hours 20 min**)
     - Last **128** one-hour candles (**5.3 days**)
     - Last **96** two-hour candles (**8 days**)
     - Last **90** daily candles (**90 days**)
     Then our small new neural network predicts the **exact same target**: will the price **1 hour later** be higher or lower, and by how much?

### Concrete Example (No Cheating Rule!)
Suppose it is **10:35 UTC**:
- Allowed: The **09:00–10:00** hourly candle (finished/closed!).
- **Blocked:** The **10:00–11:00** hourly candle (still open — peeking inside it would cheat by seeing the future!).

---

## 3. Original Proposal vs What Was Actually Built

Checking `ann_assign_3_krones_proposal.docx` line-by-line against the actual code in `research/`:

| Proposal Item | What Was Actually Built | Match? |
|---|---|---|
| Use **Kronos-small** (24.7M params, 512 context) as frozen base | Loaded `NeoQuasar/Kronos-small` (`24,741,376` params) + `Kronos-Tokenizer-base` (`3,958,042` params), both completely frozen. | Exact match |
| Investigate & fix 5 software issues (A–E) | All 5 reproduced on pinned GitHub commit `67b630e6...` and fixed in `src/kronos/corrected_kronos.py` + 21/21 pytest checks. | Exact match |
| Resample Binance 5m candles into **1h, 2h, 1d** causally | Real Binance Spot data (`2024-03-01` → `2026-12-20` UTC), 294,913 bars per coin, **0 gaps**, Mar–Jun 2024 used as warmup only. | Exact match |
| Start evaluation after Kronos's pretraining cutoff | Paper says cutoff is June 2024; 100% of Train/Val/Test start `2024-07-01` UTC. | Exact match |
| Target = next **1-hour** log return, Huber loss, AdamW, early stopping | Exact match (`ln(Close(t+1h) / Close(t))`, Huber loss `δ=0.01`, AdamW, patience=10). | Exact match |
| New trainable ANN **under 1 million** parameters | Every head is between `231,169` and `957,442` parameters. | Exact match |
| Controlled comparison `E0` → `E6` | All run on the exact same 3,248 test hours for both BTCUSDT and ETHUSDT (3 seeds for neural heads; **only 1 seed** for slow E1/E2). | Minor caveat (1 seed for E1/E2) |
| Check uncertainty interval coverage & width | Measured on Bug-Fixed Kronos `[E2]` using 5 sample paths (`cov80 ≈ 41%`, `cov90 ≈ 46%` — very overconfident!). | Done (see Issue #4 below) |
| Optional: cross-attention & disagreement features | Both built and tested (`E6a` and `E6b`). | Done |
| *Live candle integration?* | Standalone API exists (`src/integration/prediction_service.py`), leaving `MonoTrade v2.0` untouched — **but not wired to the website UI and defaults to the weakest BTC model (`E5`).** | Caveat (see Issue #7 below) |

---

## 4. Plain-English Decoder (No More Confusing `E5` Codes!)

Whenever you see a short code in the old reports or charts, here is what it **actually means in plain English**:

| Old Code | Plain-English Name | What It Sees | Trainable Size | Before / After Role |
|---|---|---|---|---|
| **E0a** | **Always Guess 0% Change** | Nothing (always says "no move") | 0 | Baseline floor ("can AI beat doing nothing?") |
| **E0b** | **Simple Math (Hand-Made Stats)** | 23 simple past return & volatility numbers | 24 weights | Baseline ("is AI even better than linear math?") |
| **E0c** | **Simple Math (Kronos Vectors)** | Frozen Kronos features for 5m, 1h, 2h, 1d | 2,049 weights | Sanity check ("do Kronos features carry signal?") |
| **E1** | **Original Kronos (5m only)** | Last 256 five-min candles (with volume) | 0 (24.7M frozen) | **BEFORE** — official GitHub model out of the box |
| **E1b** | **Original Kronos (5m, no volume)** | Last 256 five-min candles (volume set to 0) | 0 (24.7M frozen) | Tests if noisy crypto volume hurts Kronos |
| **E2** | **Bug-Fixed Kronos (5m only)** | Same as E1 + bug fixes B, C, E + 5 sample paths | 0 (24.7M frozen) | **AFTER (bug fixes)** — same AI weights, cleaner code |
| **E3** | **Frozen Kronos + 5m Neural Head** | 5m Kronos summary vector → small neural net | 231,169 weights | **AFTER (step 1)** — adds a trained head, still 5m only |
| **E4** | **4-Timeframe Simple Glue (Concat)** | 5m + 1h + 2h + 1d vectors glued side-by-side | 428,545 weights | **AFTER (step 2)** — adds 1h, 2h, 1d context |
| **E5** | **4-Timeframe Adaptive — Branch Gate** | Same 4 vectors; each votes its own importance % | 693,253 weights | **MAIN PROPOSED MODEL** (dynamic weights) |
| **E5b** | **4-Timeframe Adaptive — Joint Gate** | Same 4 vectors; all 4 *compare notes* before voting | 759,173 weights | Upgraded gate variant |
| **E5_tuned** | **4-Timeframe Adaptive — Regularized** | Same as E5 + stronger anti-memorization brakes | 693,253 weights | Validation-tuned version of E5 |
| **E6a** | **4-Timeframe Cross-Attention** | 4 vectors talk to each other via attention layer | 957,442 weights | Optional advanced fusion #1 |
| **E6b** | **4-Timeframe Disagreement Fusion** | Adds "how much do 5m vs 1d disagree?" features | 764,681 weights | Optional advanced fusion #2 |

---

## 5. Before vs After: The 5 Software Bugs Fixed in Official Kronos

These improvements are **100% real and verified** — independent of whether prices are predictable:

| Bug | What Went Wrong **BEFORE** | What Happens **AFTER** Our Fix |
|---|---|---|
| **A. Future-Data Leak** *(CSV fine-tuning)* | When normalizing training rows, it used the mean/std of *past + future* together. Spiking future prices shifted past inputs by **`1.05`**. *(Upstream PR #227 missed this file.)* | Uses **past lookback only**. Spiking future prices changes past inputs by **`0.0`**. |
| **B. Padding Mask Backwards** *(PR #428, still open upstream)* | Crashed on integer masks; on boolean masks it attended to *padding* instead of real candles, corrupting outputs by **`828.58`**! | Fixed polarity (`0 = real candle, nonzero = ignore`). Valid token drift = **`0.0`**. |
| **C. Sampling Filter Bugs** *(`top_k` / `top_p`)* | Crashed if `top_k=None`; silently ignored `top_p` if both set (kept 5 choices instead of 1); returned `None` when disabled; accepted invalid numbers. | Validates all inputs, runs `top_k` then `top_p` properly, always returns a tensor. |
| **D. Exact-Length Dataset Crash** | A CSV with *exactly 1* valid window crashed; a shorter CSV gave negative length (`-5`). | `0`, `1`, and `5` windows all work cleanly. |
| **E. Repeated Encoding & Lost Samples** | Re-encoded the exact same price chart `S` times when drawing `S` forecasts, then threw away individual paths. | Encodes **once**, then copies cheap token IDs (**5.62× faster** encoding at 10 samples, **5.53×** at 20 samples; exact same output `diff = 0.0`) and returns sample paths for uncertainty bands. |

> **Important honesty note:** These fixes make Kronos **safe, leak-free, and cleaner to train/serve**. They do **NOT** change the pretrained weights — so they are a *software reliability* upgrade, not a magical *accuracy* upgrade.

---

## 6. Real Test Results: How Many Hours Did Each Model Actually Get Right?

Test window: **August 6, 2026 (16:00 UTC) → December 19, 2026 (23:00 UTC)** (4.5 months).
- **Bitcoin (BTC):** Started `$64,632`, ended `$47,077` (**−27.2%**). Out of **3,247** moving hours (1 flat hour skipped): **1,590 went UP (49.0%)**, **1,657 went DOWN (51.0%)**. Average hourly move: **~0.32% ($217)**.
- **Ethereum (ETH):** Started `$1,911`, ended `$1,564` (**−18.1%**). Out of **3,245** moving hours (3 flat hours skipped): **1,613 went UP (49.7%)**, **1,632 went DOWN (50.3%)**. Average hourly move: **~0.38% ($7.95)**.

![Did Each Model Beat a Coin Flip?](guide_charts/01_right_vs_wrong_vs_coin_flip.png)

### How to read the chart above
- The middle black line (`0`) is a **50/50 coin flip** (`1,624` right out of `3,247` on BTC).
- **Green bar pointing right** = guessed right *more* often than a coin flip.
- **Red bar pointing left** = guessed right *less* often than a coin flip.
- The **orange dashed line** is a dumb rule: **"Always guess DOWN every single hour"** — which got **51.0% (+33 hrs)** on BTC and **50.3% (+9 hrs)** on ETH simply because prices fell during this period!

### Exact Scoreboard (Using Fair 3-Run Averages for New Neural Models)

| Model (Plain English) | BTC Right / 3,247 | BTC Accuracy | BTC Avg Miss ($) | ETH Right / 3,245 | ETH Accuracy | ETH Avg Miss ($) |
|---|---:|---:|---:|---:|---:|---:|
| *Coin flip benchmark* | *1,624 / 3,247* | *50.0%* | *—* | *1,623 / 3,245* | *50.0%* | *—* |
| *Always guess DOWN benchmark* | *1,657 / 3,247* | *51.0%* | *—* | *1,632 / 3,245* | *50.3%* | *—* |
| *Always guess $0 change* `[E0a]` | *0 (abstains)* | *—* | **$217** (32.3 bps) | *0 (abstains)* | *—* | **$7.95** (38.4 bps) |
| **Original Kronos (5m only, 1 run)** `[E1]` | **1,701** | **52.4%** | $251 (37.5 bps) | **1,650** | **50.8%** | $9.23 (44.6 bps) |
| Original Kronos (5m, no volume, 1 run) `[E1b]` | 1,672 | 51.5% | ~$246 (36.8 bps) | 1,656 | 51.0% | ~$9.19 (44.4 bps) |
| Bug-Fixed Kronos (5m, 1 run*) `[E2]` | 1,674 | 51.6% | ~$248 (37.1 bps) | 1,623 | 50.0% | ~$9.30 (44.9 bps) |
| Simple Math on 23 Stats `[E0b]` | 1,613 | 49.7% | ~$217 (32.4 bps) | 1,628 | 50.2% | ~$7.95 (38.4 bps) |
| Simple Math on Kronos 4-TF `[E0c]` | 1,650 | 50.8% | ~$217 (32.3 bps) | 1,609 | 49.6% | ~$7.95 (38.4 bps) |
| Frozen Kronos + 5m Head (3-run avg) `[E3]` | ~1,633 | 50.3% | ~$217 (32.3 bps) | ~1,617 | 49.8% | ~$7.97 (38.5 bps) |
| 4-TF Simple Glue (3-run avg) `[E4]` | ~1,629 | 50.2% | ~$218 (32.4 bps) | ~1,647 | 50.8% | ~$7.99 (38.6 bps) |
| **4-TF Adaptive Branch — MAIN (3-run avg)** `[E5]` | **~1,595** | **49.1%** | **$218** (32.4 bps) | **~1,640** | **50.5%** | **$7.97** (38.6 bps) |
| **4-TF Adaptive Joint (3-run avg)** `[E5b]` | **~1,662** | **51.2%** | ~$217 (32.3 bps) | ~1,625 | 50.1% | ~$7.98 (38.6 bps) |
| 4-TF Adaptive Tuned (3-run avg) `[E5_tuned]` | ~1,609 | 49.6% | ~$217 (32.4 bps) | ~1,648 | 50.8% | ~$7.96 (38.4 bps) |
| 4-TF Cross-Attention (3-run avg) `[E6a]` | ~1,636 | 50.4% | ~$217 (32.3 bps) | ~1,641 | 50.6% | ~$7.95 (38.4 bps) |
| 4-TF Disagreement Fusion (3-run avg) `[E6b]` | ~1,617 | 49.8% | ~$217 (32.4 bps) | ~1,640 | 50.5% | ~$7.96 (38.4 bps) |

*\*Exact right/wrong counts in the table for 3-run models use `round(avg_DA × N)`. Single-seed 42 numbers differ slightly (e.g., E5 seed 42 got 1,585/3,247 = 48.8%; E5b seed 42 got 1,678/3,247 = 51.7%). See Issue #3 below.*
*Note: `1 bps` (basis point) simply means `0.01%`, so `32.3 bps = 0.323%`. `~` dollar miss values are approximated from bps × average test price; BTC `E0a`, `E1`, `E5` are exact from candle prices.*

### Wait — Was `52.4%` (Original Kronos) Actually Real or Luck?
Using a standard coin-flip check (binomial test):
- **vs 50.0% coin flip:** BTC Original Kronos (`1,701/3,247 = 52.39%`) IS unlikely by pure 50/50 luck (`p = 0.0069`). **Every other model** on BTC and ETH was statistically indistinguishable from a 50/50 coin flip (`p > 0.05`).
- **vs Always-Guess-DOWN (`51.03%` on BTC):** Even Original Kronos (`52.39%`) was **NOT** statistically proven better than just guessing DOWN every hour (`p = 0.127`)! Meanwhile, our main model `E5` (`48.81%`, seed 42) was **significantly WORSE** than Always-Guess-DOWN (`p = 0.012`).

---

## 7. Explaining the Confusing Old Charts (Bar Chart & "Point Chart")

You said you couldn't make sense of the bar chart and point chart. Here is the plain-English translation of both!

![Why Our Model's Error Looked Smaller](guide_charts/02_why_error_looks_smaller_flat_guesses.png)

1. **The "Point Chart" (`03_actual_vs_predicted.png`):**
   - Each dot is **one real hour** (3,248 dots total).
   - **Left-to-right** = what BTC *actually* moved that hour.
   - **Up-and-down** = what the AI *guessed* BTC would move that hour.
   - A **perfect** AI would put every dot along the red diagonal line (`guessed +1%` when it moved `+1%`).
   - Instead, **Original Kronos** formed a big round cloud (wild guesses up to ±2% that missed often).
   - **Our New Model (`E5`)** formed a **flat pancake stuck near `0%`**! It learned: *"1-hour crypto moves are unpredictable — guessing almost `$0` keeps my average penalty small."*
2. **The Old "MAE Bar Chart" (`05_model_mae_comparison.png`):**
   - It **cut off the bottom of the Y-axis** (starting at `29 bps` instead of `0 bps`!), making `37.5 bps` (`$251`) look **5× worse** than `32.3 bps` (`$217`). In reality, the gap is only **16%**.
   - Worse, it made the new models look like a giant `13.6%` scientific win over Original Kronos — when really they just **matched the "Always Guess $0" gray bar** (`32.3 bps`) by predicting tiny `$15` nudges!
3. **The Old "Win Rate vs Profit Factor Bubble Chart" (`B07_win_rate_vs_profit_factor.png`):**
   - Shows **two separate trading scores**: how often trades win (left-to-right) vs total dollars won ÷ total dollars lost (up-and-down; above `1.0` = profit before fees).
   - Several labels in that chart overlapped (`E1b` on `E2`, `E3` on `E6b`, `E5_t` clipped at the edge), which made it even harder to read.

---

## 8. Which Timeframes Actually Helped? (5m vs 1h vs 2h vs 1d)

![Which Timeframes Actually Helped?](guide_charts/03_which_timeframes_actually_helped.png)

Here is one of the **most genuinely useful discoveries** hidden in the project:
- **Best combination on BOTH coins:** **5m + 1h with Adaptive Weights (`ABL_adapt_5m_1h`)**!
  - BTC: **51.24%** (~1,664/3,247 right, **+40 hrs** above coin flip)
  - ETH: **51.90%** (~1,684/3,245 right, **+62 hrs** above coin flip)
- **Surprising lesson:** Throwing in `2h` and `1d` **hurt** the main Branch-Gate model on BTC (dropped from `51.2%` down to `49.1%`!). Extra timeframes added more noise and made a small 15,153-row training set harder to learn cleanly.
- *Reminder:* Even `5m + 1h Adaptive` was only ~1–2% above 50% (and close to the "Always DOWN" line on BTC), so it's a promising research clue — **not** a guaranteed profit edge.

---

## 9. Candle-by-Candle Look: Real Live-Style Test Log (Last 12 Hours of Test Data)

Here is literally what happened on **December 19, 2026** (the final 12 unseen hours), the way a trader actually reads a log:

| Time (UTC) | Actual BTC Move | Direction | Orig Kronos (5m) | 4-TF Main `[E5]` | 4-TF Joint `[E5b]` |
|---|---|---|---|---|---|
| 12:00 | `$47,231 → $47,208` (−0.05%) | DOWN | −0.34% ✅ | −0.002% ✅ | −0.019% ✅ |
| 13:00 | `$47,208 → $47,299` (+0.19%) | UP | −0.03% ❌ | +0.011% ✅ | −0.035% ❌ |
| 14:00 | `$47,299 → $47,284` (−0.03%) | DOWN | +0.01% ❌ | +0.003% ❌ | −0.020% ✅ |
| 15:00 | `$47,284 → $47,248` (−0.08%) | DOWN | −0.05% ✅ | +0.008% ❌ | −0.029% ✅ |
| 16:00 | `$47,248 → $47,181` (−0.14%) | DOWN | +0.26% ❌ | +0.036% ❌ | −0.015% ✅ |
| 17:00 | `$47,181 → $46,841` (−0.72%) | **DOWN** | −0.03% ✅ | +0.024% ❌ | −0.017% ✅ |
| 18:00 | `$46,841 → $46,865` (+0.05%) | UP | +0.21% ✅ | +0.024% ✅ | −0.022% ❌ |
| 19:00 | `$46,865 → $46,926` (+0.13%) | UP | +0.41% ✅ | +0.018% ✅ | −0.025% ❌ |
| 20:00 | `$46,926 → $46,988` (+0.13%) | UP | +0.05% ✅ | +0.025% ✅ | −0.019% ❌ |
| 21:00 | `$46,988 → $47,217` (+0.49%) | UP | +0.03% ✅ | +0.023% ✅ | −0.016% ❌ |
| 22:00 | `$47,217 → $47,166` (−0.11%) | DOWN | +0.06% ❌ | +0.026% ❌ | +0.002% ❌ |
| 23:00 | `$47,166 → $47,077` (−0.19%) | DOWN | −0.10% ✅ | +0.034% ❌ | −0.010% ✅ |
| **12-hour score** | *5 UP, 7 DOWN* | | **8/12 right** | **6/12 right** | **6/12 right** |

Look closely at the **tiny numbers** in the last two columns:
- `4-TF Main [E5]` guessed **UP on 11 out of 12 hours** — always around `+0.01%` to `+0.03%`!
- `4-TF Joint [E5b]` guessed **DOWN on 11 out of 12 hours** — always around `−0.01%` to `−0.03%`!
- **That is the smoking gun.** The neural heads weren't smartly reading candles — they mostly picked one slight lean (UP or DOWN) and hugged zero!

*(Warning: never judge a model on just 12 hours! We only show these 12 hours so you can **see** what a prediction looks like. Real accuracy comes from the full 3,247-hour scoreboard in Section 6.)*

---

## 10. All Real Issues Found in the Project Audit

Here is a complete, honest list of **every technical, experimental, and documentation issue** found when checking the code, data, models, and reports:

![Hidden Issue: One-Sided Bias & Rally vs Crash](guide_charts/04_real_market_test_bias_and_crash.png)

### Serious Experimental / Modeling Issues
1. **Models collapsed toward near-zero & got stuck on one-sided bias.**
   - Best training epoch for almost every neural head (`E3`–`E6`) was **epoch 1, 2, or 3** (it immediately started overfitting after 1–2 passes!).
   - On **Bitcoin**, `E5` predicted **UP 80.6% of the time** during a **−27% falling market** (and got only **47.9%** right during the Oct–Dec crash!).
   - On **Ethereum**, `E0b Ridge` predicted **DOWN 99.4% of the time**, and `E5b` flipped to **70.5% UP**.
   - **Fix idea:** Predict **classification / probability** (`P(up > fees)` with balanced loss or focal loss) or train directly on **multi-hour targets** (e.g., 4h/1d moves where signal is less swamped by noise and fees) instead of Huber regression on noisy 1-hour returns.
2. **Unfair E1 vs E2 comparison (different batch sizes broke RNG matching!).**
   - In `run_kronos_baselines.py`, `E1` ran with `batch_size=64` (VRAM **2,800 MB**) while `E2` ran with `batch_size=32` (VRAM **1,459 MB**), and random seeds reset per batch (`seed + start`).
   - Because of that, `E1` and `E2` got **different random numbers** (only **71.7%** BTC / **72.4%** ETH sign agreement!).
   - Two bad side effects: (a) the old table makes it look like `E2` cut GPU memory in half — it didn't, batch size was halved; (b) the apparent `p=0.026` RMSE drop of `E2` over `E1` is random sampling noise, not proof the bug fixes improved predictions.
   - **Fix idea:** Re-run `E1` and `E2` with identical `batch_size=32` and a per-timestamp seed.
3. **Tiny sample count (`sample_count=5`) made `E2` wildly overconfident.**
   - `E2`'s "80% price range" only caught the real future price **41.8%** of the time (BTC) / **40.6%** (ETH); its "90% range" only caught **46.1%** / **45.4%**.
   - Mathematically, 5 random samples can't even reliably form an 80%/90% range (`min` to `max` of 5 draws only spans `66.7%` of a true distribution!).
   - **Fix idea:** Use at least `20–50` samples (which also takes full advantage of Fix E's `5.5×` encoding speedup!).
4. **Apples-to-oranges trading simulation.**
   - `E1`/`E2` traded **all 3,248 hours** (`threshold=0.0`, because validation was never run on them), while `E3`–`E6` used validation-tuned thresholds that sat in cash **~90% of the time** (only `70–327` active hours). Comparing their fee-adjusted returns directly is unfair unless you compare everyone at `threshold=0` too.
5. **The "+7.3% profit" on ETH `E6b` is tiny-sample luck.**
   - `E6b` on ETHUSDT only took **26 trades** (`92` active hours out of `3,248`, 2.8% of the time!), predicted **UP 90.9%** overall, scored **49.0%** directional accuracy across the full test set, and **lost −42.9%** on BTCUSDT. Don't trust 26 trades as a winning strategy.

### Code & Service Minor Issues
6. **Stale dimension labels & minor feature misnaming:**
   - `extract_features.py` docstring and `train_mtf.py` default `d_in=832` say `832`, while actual `Kronos-small` cached vectors are `512` (the code safely reads the real shape `512` at runtime, so results aren't corrupted — just confusing for readers).
   - `build_datasets.py` names a column `rv_24h`, but computes `std` over `256` five-minute bars (**21 hours 20 min**, not 24 hours / 288 bars).
7. **Live prediction service (`src/integration/prediction_service.py`) inefficiencies & default model:**
   - Defaults to `E5_mtf_adaptive` — the **lowest** BTC directional-accuracy model (`49.1%`).
   - Calls Binance to download **100 days of 5m candles** (~28,800 bars = 29 sequential API calls) on *every single* `/latest` request instead of caching recent candles incrementally.
8. **Missing `4h` timeframe & missing `1-seed` note on `E1`/`E2`:**
   - If you specifically want **5m + 4h**, `4h` candles need to be added to `build_datasets.py`, re-extracted (~1 min), and retrained (~2 min).
   - `E1`, `E1b`, and `E2` ran on **1 random seed only** (due to ~15 min GPU runtime each).

### Documentation / Chart Issues (Why It Felt So Confusing!)
9. **Mixed seed-42 vs 3-seed numbers across tables:**
   - `summary_main_models.csv` shows **3-seed averages** (e.g., `E5` BTC = `49.12%`, `E3` BTC = `50.28%`), while `detailed_beginner_metrics.json`, `B05`, and `pairwise_tests.json` use **seed 42 only** (e.g., `E5` BTC = `48.81%`, `E3` BTC = `51.19%`).
10. **Charts used confusing codes, truncated axes, and overlapping labels:**
    - `05_model_mae_comparison.png` cut the Y-axis at `29 bps` (visually exaggerating a `16%` difference).
    - `07_directional_accuracy_comparison.png` drew `Zero-return` as `0%` (empty gap) and omitted the `Always-DOWN` line (`51.0%` BTC).
    - `B07_win_rate_vs_profit_factor.png` had overlapping/clipped labels (`E1b`/`E2`, `E3`/`E6b`, `E5_t`).
    - `B08_worked_case_studies_btcusdt.png` Case Study 2 looked like `E5b` "won" during a `−5.26%` crash — when actually **both** models guessed UP (`E5b` just guessed closer to zero: `+0.043%`!).
11. **Reports felt too dense / academic:**
    - Even the existing `KRONOS_MTF_COMPLETE_BEGINNER_FRIENDLY_FYP_REPORT.docx` still runs 135 paragraphs, 19 tables, and 24 charts labeled with codes (`E5`, `ABL_*`, `PF_h`, `dm_abs`).

---

## 11. What a Professional Would Do Next (Simple Priority Order)

1. **For your university submission/defense right now:** Keep the existing findings **100% honest** — examiners actually *love* honest negative results when leakage checks and bug fixes are airtight. Use the 4 new charts in `research/reports/guide_charts/` and this guide to explain *before vs after*, *why MAE looked smaller*, and *why `5m + 1h` beat all 4 timeframes*.
2. **Quick, high-impact fixes (1–2 hours total):**
   - Re-run `E1` vs `E2` with **matched `batch_size=32`** and per-timestamp seeding (fixes the unfair comparison and memory label).
   - Fix the tiny `d_in=832` docstring / `rv_24h` label / default model tag in `prediction_service.py` (point it to `E5b` or `ABL_adapt_5m_1h` with a clear disclaimer).
   - Add an incremental candle cache to `prediction_service.py`.
3. **If you want to actually chase *better* trading accuracy:**
   - **Predict longer moves** (e.g., **4-hour or 24-hour** returns instead of 1-hour returns) so typical moves are much bigger than the 30 bps round-trip trading fee!
   - **Add `4h` candles** and test a compact **`5m + 1h + 4h`** model (since `5m + 1h` already beat all 4!).
   - **Switch loss/target** from Huber regression (which collapses to `0%`) to **UP / DOWN / NO-TRADE classification** (only bet when confidence beats the fee hurdle).
   - **Use more sample paths** (20–50 instead of 5) if you want real uncertainty bands from Kronos.
   - **Fine-tune lightly (e.g., LoRA on Kronos's top layer)** instead of only reading frozen vectors, since frozen vectors stopped learning after epoch 1–2.

---

## 12. Where Everything Lives

- **Original Proposal:** [`ann_assign_3_krones_proposal.docx`](file:///D:/kronons%20ann/ann_assign_3_krones_proposal.docx)
- **This Plain-English Guide:** [`PLAIN_ENGLISH_PROJECT_GUIDE.md`](file:///D:/kronons%20ann/research/reports/PLAIN_ENGLISH_PROJECT_GUIDE.md)
- **4 New Easy Charts:** [`research/reports/guide_charts/`](file:///D:/kronons%20ann/research/reports/guide_charts/)
- **Existing Full Technical Report:** [`FINAL_KRONOS_MTF_RESEARCH_REPORT.pdf`](file:///D:/kronons%20ann/research/reports/FINAL_KRONOS_MTF_RESEARCH_REPORT.pdf)
- **Existing Long Beginner Report:** [`KRONOS_MTF_COMPLETE_BEGINNER_FRIENDLY_FYP_REPORT.pdf`](file:///D:/kronons%20ann/research/reports/KRONOS_MTF_COMPLETE_BEGINNER_FRIENDLY_FYP_REPORT.pdf)
- **Spreadsheet of Raw Numbers:** [`EXPERIMENT_RESULTS.xlsx`](file:///D:/kronons%20ann/research/reports/EXPERIMENT_RESULTS.xlsx)
- **Bug Fix Code:** [`corrected_kronos.py`](file:///D:/kronons%20ann/research/src/kronos/corrected_kronos.py)
- **Bug Fix Proof Log:** [`RELIABILITY_AUDIT.md`](file:///D:/kronons%20ann/research/docs/RELIABILITY_AUDIT.md)
- **New Neural Head Code:** [`kronos_mtf.py`](file:///D:/kronons%20ann/research/src/architectures/kronos_mtf.py)
- **Training Script:** [`train_mtf.py`](file:///D:/kronons%20ann/research/src/training/train_mtf.py)
- **Baseline Script:** [`run_kronos_baselines.py`](file:///D:/kronons%20ann/research/src/kronos/run_kronos_baselines.py)
- **Live Prediction Service:** [`prediction_service.py`](file:///D:/kronons%20ann/research/src/integration/prediction_service.py)
- **21 Automated Tests (all passing):** [`research/tests/`](file:///D:/kronons%20ann/research/tests/)
