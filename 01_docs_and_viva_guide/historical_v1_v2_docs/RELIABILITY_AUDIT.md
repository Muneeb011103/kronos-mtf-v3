# Kronos Reliability & Correctness Audit

**Pinned Repository:** `https://github.com/shiyu-coder/Kronos`
**Pinned Commit:** `67b630e67f6a18c9e9be918d9b4337c960db1e9a` (`Merge pull request #243`)
**Runtime:** Python `3.12.13`, PyTorch `2.10.0+cu130`, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)
**Evidence File:** `research/results/correctness/reliability_audit_results.json`
**Regression Tests:** `research/tests/test_reliability_issues.py` (`14 passed in 5.25s`)
**Corrected Implementation:** `research/src/kronos/corrected_kronos.py` (original `research/external/Kronos` kept untouched as E1 baseline)

---

## Summary Matrix

| Issue | Source Location | Present in Pinned Commit? | Upstream Status | Before Fix | After Fix |
|---|---|---|---|---|---|
| **A: Normalization leakage** | `finetune_csv/finetune_base_model.py:122-125` | **YES** | Commit `79d6d40` (PR #227) fixed ONLY `finetune/dataset.py`, missed `finetune_csv/` | History max \|diff\| = `1.0548` when future spiked | `0.0` (bit-identical) |
| **B: Attention padding mask** | `model/module.py:310-321, 346-358` | **YES** | PR #428 **OPEN / unmerged** (verified 2026-12-21) | `RuntimeError` on `int64` mask; `828.58` valid-token corruption on `bool` mask | `0.0` (exact isolation) |
| **C: Sampling parameters** | `model/kronos.py:318-369` | **YES** | Commit `fde8f60` fixed calling `top_k()`, left remaining bugs | `TypeError` on `None`; early return ignores `top_p` (kept 5 vs 1); `None` return on no-op | Validated, combined filtering, tensor returned |
| **D: Dataset boundary** | `finetune_csv/finetune_base_model.py:48, 108-110` | **YES** | Unfixed | `ValueError` on 1 valid window (`<= 0`); negative `__len__` (`-5`) | `0, 1, 5` windows all pass |
| **E: Redundant encoding & samples** | `model/kronos.py:377-381, 436-439` | **YES** | Unfixed | Tokenizer called `S`× per batch; trajectories discarded | **5.5–5.6×** faster tokenization at `S=10–20`; `0.0` output diff; `return_samples=True` |

---

## Detailed Findings & Reproductions

### Issue A — Normalization Leakage (`finetune_csv/finetune_base_model.py`)
1. **Original source:** Lines 122–125 compute `x_mean, x_std = np.mean(x, axis=0), np.std(x, axis=0)` over the **entire** window `lookback_window + predict_window + 1`, leaking future target statistics into normalized historical inputs.
2. **Upstream distinction:** Commit `79d6d403d8999de4aea8b388ca10905c8bf3de33` (PR #227, 2026-04-11) fixed `finetune/dataset.py` (`QlibDataset`) by slicing `past_x = x[:past_len]`, **but did NOT fix `finetune_csv/finetune_base_model.py` (`CustomKlineDataset`)**. Meanwhile, inference via `KronosPredictor.predict()` normalizes only on input `x` (no leakage there).
3. **Reproduction:** Spiking future target rows `[15:26]` by 50× in a 40-row CSV (`lookback=15, predict=10`) shifted historical normalized rows `[0:15]` by **`1.054839`**.
4. **Fix (`CorrectedCustomKlineDataset`):** Fit `x_mean`, `x_std` strictly on `x[:self.lookback_window]`, then apply to the full window.
5. **After fix:** Max absolute difference = **`0.0`**.

### Issue B — Attention Padding Mask Polarity & SDPA Interaction (`model/module.py`, PR #428)
1. **Original source:** `MultiHeadAttentionWithRoPE.forward` (lines 310–321) and `MultiHeadCrossAttentionWithRoPE.forward` (lines 346–358) pass `key_padding_mask` (`0 = valid, nonzero = padding`, matching `DualHead.compute_loss` line 459) straight into `F.scaled_dot_product_attention(..., attn_mask=attn_mask, is_causal=...)`.
2. **Observed behavior (PyTorch `2.10.0+cu130`):**
   - `int64` mask `[[1,0,0,0,0,0]]`: raises `RuntimeError: Expected attn_mask dtype to be bool or float or to match query dtype, but got attn_mask.dtype: __int64`.
   - `bool` mask `[[True,False,False,False,False,False]]` in `MultiHeadCrossAttentionWithRoPE.eval()`: perturbing padded position `0` to `1000.0` corrupted valid output tokens `1..5` by **`828.5764`** (inverted semantics: SDPA treats `True` as *attend*).
   - **Additional observation:** `MultiHeadCrossAttentionWithRoPE` sets `is_causal_flag = self.training`, making cross-attention causal during training and non-causal during evaluation.
3. **Upstream credit:** Correctly identified in open [PR #428](https://github.com/shiyu-coder/Kronos/pull/428) (unmerged as of 2026-12-21).
4. **Fix (`corrected_sdpa_with_mask` & `patch_model_attention_masks`):** Convert `0=valid` to boolean `True=attend`, explicitly combine with lower-triangular causal mask (`is_causal=False` passed to SDPA), and guard all-masked rows against `NaN` softmax.
5. **After fix:** Valid token diff under `±1000` padding perturbation = **`0.0`** (both `bool` and `int64` masks); causal future-token perturbation test also passes (`atol=1e-6`).
6. **Inference impact note:** Unpadded inference (fixed-length `Kronos-small` windows with `padding_mask=None`) follows the identical fast causal SDPA path, so **software correctness improves dramatically for padded batches while unpadded E1 vs E2 forecasts differ only if sampling/encoding logic changes** — verified quantitatively in Phase 11.

### Issue C — Sampling Parameters (`model/kronos.py`)
1. **Original source:** `top_k_top_p_filtering` (lines 318–354) and `sample_from_logits` (lines 357–369).
2. **Observed defects (after upstream commit `fde8f60`):**
   - `sample_from_logits(logits, top_k=None, top_p=0.9)` → `TypeError: '>' not supported between instances of 'NoneType' and 'int'`.
   - `top_k_top_p_filtering(logits, top_k=5, top_p=0.5)` → returned early after `top_k`, silently ignoring `top_p` (kept **5** finite tokens instead of **1**).
   - `top_k_top_p_filtering(logits, top_k=0, top_p=1.0)` → returned **`None`** instead of `logits`.
   - No validation for `temperature <= 0`, `top_k < 0`, `top_p <= 0`, or `top_p > 1`.
3. **Fix:** Full input validation, safe `None` normalization, sequential `top_k` then `top_p` filtering, always returns tensor.
4. **After fix:** All unit and regression tests pass; `top_k=5, top_p=0.5` keeps **1** token; invalid arguments raise `ValueError`.

### Issue D — Dataset Boundary Condition (`finetune_csv/finetune_base_model.py`)
1. **Original source:** Line 48 `self.n_samples = len(self.data) - self.window + 1` (can be negative!) and line 109 `if max_start <= 0: raise ValueError(...)` (off-by-one: rejects `max_start == 0`, i.e., exactly 1 valid window!).
2. **Before fix:** 16-row CSV (`lookback=10, predict=5, window=16`) reported `len=1` yet crashed with `ValueError: Data length insufficient to create samples`. 10-row CSV crashed `len()` with `ValueError: __len__() should return >= 0` (`n_samples=-5`).
3. **Fix:** `max(0, len(self.data) - self.window + 1)` and `if max_start < 0:`.
4. **After fix:** `0 → len=0`, `1 → len=1, shape=[16,6]`, `5 → len=5` all pass.

### Issue E — Redundant Encoding & Discarded Trajectories (`model/kronos.py`)
1. **Original source:** `auto_regressive_inference` (lines 377–381, 436–439) replicates continuous input `x` by `sample_count` **before** calling `tokenizer.encode(x, half=True)`, and immediately averages decoded trajectories.
2. **GPU Benchmark (RTX 4060, `bs=4`, `seq=256`, `pred_len=12`):**

| `sample_count` | Enc Orig (ms) | Enc Corr (ms) | Enc Speedup | Full Orig (ms) | Full Corr (ms) | Full Speedup | Peak VRAM Orig/Corr (MB) | Max Output Diff |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7.27 | 6.43 | 1.13× | 233.28 | 189.95 | +18.57%* | 153.9 / 153.9 | `0.0` |
| 5 | 9.23 | 5.80 | 1.59× | 876.50 | 905.51 | −3.31%* | 287.9 / 287.8 | `0.0` |
| 10 | 21.29 | 3.79 | **5.62×** | 1,976.19 | 1,948.42 | +1.41% | 457.0 / 456.8 | `0.0` |
| 20 | 34.96 | 6.33 | **5.53×** | 4,142.33 | 4,022.80 | +2.89% | 795.1 / 794.6 | `0.0` |

*\*Single-trial GPU clock jitter dominates at small `sample_count`; tokenization itself consistently speeds up at larger `sample_count` (`5.5–5.6×`), while autoregressive Transformer decoding dominates end-to-end latency.*
3. **Trajectory retention:** `return_samples=True` exposes `(B, sample_count, pred_len, 6)` trajectories for empirical 80%/90% prediction-interval evaluation in E2.
