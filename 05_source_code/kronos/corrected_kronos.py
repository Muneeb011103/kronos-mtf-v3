"""Corrected Kronos components addressing verified issues in commit 67b630e6.

Keeps research/external/Kronos untouched as the exact E1 reference baseline.
Each fix corresponds 1-to-1 with an issue audited in docs/RELIABILITY_AUDIT.md:
- Issue A: Normalization leakage in CustomKlineDataset (fit on lookback only)
- Issue B: key_padding_mask polarity & SDPA interaction (PR #428)
- Issue C: Sampling parameter validation, None-handling, and combined top-k/top-p
- Issue D: CustomKlineDataset exact-length boundary condition & negative __len__
- Issue E: Encode once before sample_count replication + optional return_samples
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from tqdm import trange

KRONOS_REPO = Path(r"D:\kronons ann\research\external\Kronos")
if str(KRONOS_REPO) not in sys.path:
    sys.path.insert(0, str(KRONOS_REPO))

from model.kronos import Kronos, KronosPredictor, KronosTokenizer, calc_time_stamps  # noqa: E402


# ---------------------------------------------------------------------------
# Issue B: Corrected key_padding_mask semantics for PyTorch SDPA (PR #428)
# ---------------------------------------------------------------------------

def build_combined_sdpa_mask(
    q_len: int,
    k_len: int,
    key_padding_mask: torch.Tensor | None,
    is_causal: bool,
    device: torch.device,
) -> tuple[torch.Tensor | None, bool]:
    """Build a boolean attn_mask where True = ATTEND, False = MASK OUT.

    Kronos convention (matching DualHead.compute_loss):
        key_padding_mask == 0 -> valid token
        key_padding_mask != 0 -> padded token
    """
    if key_padding_mask is None:
        return None, is_causal

    if key_padding_mask.dtype == torch.bool:
        valid_k = ~key_padding_mask
    else:
        valid_k = key_padding_mask == 0

    # [B, 1, 1, k_len]
    mask = valid_k[:, None, None, :]
    if is_causal:
        causal = torch.ones((q_len, k_len), dtype=torch.bool, device=device).tril(diagonal=0)
        mask = mask & causal[None, None, :, :]
    else:
        mask = mask.expand(-1, 1, q_len, -1)
    return mask, False


def corrected_sdpa_with_mask(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    key_padding_mask: torch.Tensor | None,
    is_causal: bool,
    dropout_p: float,
) -> torch.Tensor:
    """Safe scaled_dot_product_attention honoring 0=valid, nonzero=pad polarity."""
    q_len = q.shape[-2]
    k_len = k.shape[-2]
    attn_mask, use_causal_flag = build_combined_sdpa_mask(q_len, k_len, key_padding_mask, is_causal, q.device)
    if attn_mask is None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=dropout_p, is_causal=use_causal_flag)

    # Guard rows where ALL keys are masked (e.g. leading padded query positions) to avoid NaN softmax.
    has_valid = attn_mask.any(dim=-1, keepdim=True)  # [B, 1, q_len, 1]
    safe_mask = attn_mask.clone()
    all_masked = ~has_valid
    if all_masked.any():
        # Temporarily unmask key 0 for numerical stability, then zero out those rows.
        safe_mask = safe_mask.masked_fill(all_masked & (torch.arange(k_len, device=q.device)[None, None, None, :] == 0), True)

    out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_mask, dropout_p=dropout_p, is_causal=False)
    if all_masked.any():
        out = out.masked_fill(all_masked, 0.0)
    return out


def patch_model_attention_masks(model: Kronos, fix_cross_attn_eval_causal: bool = False) -> Kronos:
    """Monkey-patch MultiHeadAttentionWithRoPE and MultiHeadCrossAttentionWithRoPE on a loaded Kronos instance."""
    for mod in model.modules():
        cls_name = mod.__class__.__name__
        if cls_name == "MultiHeadAttentionWithRoPE":
            def _make_self_fwd(m):
                def _fwd(x, key_padding_mask=None):
                    bsz, seq_len, _ = x.shape
                    q = m.q_proj(x).view(bsz, seq_len, m.n_heads, m.head_dim).transpose(1, 2)
                    k = m.k_proj(x).view(bsz, seq_len, m.n_heads, m.head_dim).transpose(1, 2)
                    v = m.v_proj(x).view(bsz, seq_len, m.n_heads, m.head_dim).transpose(1, 2)
                    q, k = m.rotary(q, k)
                    dp = m.attn_dropout_p if m.training else 0.0
                    attn_out = corrected_sdpa_with_mask(q, k, v, key_padding_mask, is_causal=True, dropout_p=dp)
                    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, m.d_model)
                    return m.resid_dropout(m.out_proj(attn_out))
                return _fwd
            mod.forward = _make_self_fwd(mod)
        elif cls_name == "MultiHeadCrossAttentionWithRoPE":
            def _make_cross_fwd(m):
                def _fwd(query, key, value, key_padding_mask=None):
                    bsz, q_len, _ = query.shape
                    _, seq_len, _ = key.shape
                    q = m.q_proj(query).view(bsz, q_len, m.n_heads, m.head_dim).transpose(1, 2)
                    k = m.k_proj(key).view(bsz, seq_len, m.n_heads, m.head_dim).transpose(1, 2)
                    v = m.v_proj(value).view(bsz, seq_len, m.n_heads, m.head_dim).transpose(1, 2)
                    q, k = m.rotary(q, k)
                    dp = m.attn_dropout_p if m.training else 0.0
                    is_causal = True if fix_cross_attn_eval_causal else m.training
                    attn_out = corrected_sdpa_with_mask(q, k, v, key_padding_mask, is_causal=is_causal, dropout_p=dp)
                    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, m.d_model)
                    return m.resid_dropout(m.out_proj(attn_out))
                return _fwd
            mod.forward = _make_cross_fwd(mod)
    return model


# ---------------------------------------------------------------------------
# Issue C: Validated top-k / top-p combined filtering and sampling
# ---------------------------------------------------------------------------

def corrected_top_k_top_p_filtering(
    logits: torch.Tensor,
    top_k: int | None = 0,
    top_p: float | None = 1.0,
    filter_value: float = -float("Inf"),
    min_tokens_to_keep: int = 1,
) -> torch.Tensor:
    """Apply top-k AND/OR top-p filtering sequentially with full validation."""
    if min_tokens_to_keep < 1:
        raise ValueError(f"min_tokens_to_keep must be >= 1, got {min_tokens_to_keep}")
    k = 0 if top_k is None else top_k
    p = 1.0 if top_p is None else top_p
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError(f"top_k must be None or a non-negative integer, got {top_k!r}")
    if isinstance(p, bool) or not isinstance(p, (int, float, np.floating, np.integer)) or not math.isfinite(float(p)) or float(p) <= 0.0 or float(p) > 1.0:
        raise ValueError(f"top_p must be None or in (0, 1], got {top_p!r}")

    logits = logits.clone()
    k = int(k)
    p = float(p)

    if k > 0:
        k_eff = min(max(k, min_tokens_to_keep), logits.size(-1))
        indices_to_remove = logits < torch.topk(logits, k_eff)[0][..., -1, None]
        logits[indices_to_remove] = filter_value

    if p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
        sorted_indices_to_remove = cumulative_probs > p
        if min_tokens_to_keep > 1:
            sorted_indices_to_remove[..., :min_tokens_to_keep] = False
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = False
        indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
        logits[indices_to_remove] = filter_value

    return logits


def corrected_sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    sample_logits: bool = True,
) -> torch.Tensor:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float, np.floating, np.integer)) or not math.isfinite(float(temperature)) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be a finite positive number, got {temperature!r}")
    scaled = logits / float(temperature)
    if top_k is not None or top_p is not None:
        scaled = corrected_top_k_top_p_filtering(scaled, top_k=top_k, top_p=top_p)
    probs = F.softmax(scaled, dim=-1)
    if not sample_logits:
        _, x = torch.topk(probs, k=1, dim=-1)
    else:
        x = torch.multinomial(probs, num_samples=1)
    return x


# ---------------------------------------------------------------------------
# Issue A & Issue D: Leak-free, boundary-safe CustomKlineDataset
# ---------------------------------------------------------------------------

class CorrectedCustomKlineDataset(Dataset):
    """Fixes Issue A (lookback-only normalization) and Issue D (exact-length window)."""

    def __init__(
        self,
        data_path: str | Path,
        data_type: str = "train",
        lookback_window: int = 90,
        predict_window: int = 10,
        clip: float = 5.0,
        seed: int = 100,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ):
        self.data_path = str(data_path)
        self.data_type = data_type
        self.lookback_window = lookback_window
        self.predict_window = predict_window
        self.window = lookback_window + predict_window + 1
        self.clip = clip
        self.seed = seed
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.feature_list = ["open", "high", "low", "close", "volume", "amount"]
        self.time_feature_list = ["minute", "hour", "weekday", "day", "month"]
        self.py_rng = random.Random(seed)

        self._load_and_preprocess_data()
        self._split_data_by_time()
        self.n_samples = max(0, len(self.data) - self.window + 1)

    def _load_and_preprocess_data(self) -> None:
        df = pd.read_csv(self.data_path)
        df["timestamps"] = pd.to_datetime(df["timestamps"])
        df = df.sort_values("timestamps").reset_index(drop=True)
        self.timestamps = df["timestamps"].copy()
        df["minute"] = df["timestamps"].dt.minute
        df["hour"] = df["timestamps"].dt.hour
        df["weekday"] = df["timestamps"].dt.weekday
        df["day"] = df["timestamps"].dt.day
        df["month"] = df["timestamps"].dt.month
        self.data = df[self.feature_list + self.time_feature_list].copy()
        if self.data.isnull().any().any():
            self.data = self.data.ffill()

    def _split_data_by_time(self) -> None:
        total = len(self.data)
        train_end = int(total * self.train_ratio)
        val_end = int(total * (self.train_ratio + self.val_ratio))
        if self.data_type == "train":
            self.data = self.data.iloc[:train_end].copy()
            self.timestamps = self.timestamps.iloc[:train_end].copy()
        elif self.data_type == "val":
            self.data = self.data.iloc[train_end:val_end].copy()
            self.timestamps = self.timestamps.iloc[train_end:val_end].copy()
        elif self.data_type == "test":
            self.data = self.data.iloc[val_end:].copy()
            self.timestamps = self.timestamps.iloc[val_end:].copy()
        else:
            raise ValueError(f"Unknown data_type: {self.data_type}")

    def set_epoch_seed(self, epoch: int) -> None:
        self.py_rng.seed(self.seed + epoch)
        self.current_epoch = epoch

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        max_start = len(self.data) - self.window
        if max_start < 0 or self.n_samples == 0:
            raise ValueError("Data length insufficient to create samples")
        if idx < 0 or idx >= self.n_samples:
            raise IndexError(f"Index {idx} out of range for dataset of length {self.n_samples}")

        if self.data_type == "train":
            epoch = getattr(self, "current_epoch", 0)
            start_idx = (idx * 9973 + (epoch + 1) * 104729) % (max_start + 1)
        else:
            start_idx = idx % (max_start + 1)

        window_data = self.data.iloc[start_idx : start_idx + self.window]
        x = window_data[self.feature_list].values.astype(np.float32)
        x_stamp = window_data[self.time_feature_list].values.astype(np.float32)

        # Fix A: fit mean/std strictly on historical lookback observations only.
        past_x = x[: self.lookback_window]
        x_mean = np.mean(past_x, axis=0)
        x_std = np.std(past_x, axis=0)
        x = (x - x_mean) / (x_std + 1e-5)
        x = np.clip(x, -self.clip, self.clip)

        return torch.from_numpy(x), torch.from_numpy(x_stamp)


# ---------------------------------------------------------------------------
# Issue E: Encode once before sample_count replication + optional trajectories
# ---------------------------------------------------------------------------

def corrected_auto_regressive_inference(
    tokenizer: KronosTokenizer,
    model: Kronos,
    x: torch.Tensor,
    x_stamp: torch.Tensor,
    y_stamp: torch.Tensor,
    max_context: int,
    pred_len: int,
    clip: float = 5.0,
    T: float = 1.0,
    top_k: int | None = 0,
    top_p: float | None = 0.99,
    sample_count: int = 5,
    verbose: bool = False,
    return_samples: bool = False,
    sample_logits: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    if sample_count < 1:
        raise ValueError(f"sample_count must be >= 1, got {sample_count}")
    if pred_len < 1:
        raise ValueError(f"pred_len must be >= 1, got {pred_len}")

    with torch.no_grad():
        x = torch.clip(x, -clip, clip)
        orig_bsz = x.size(0)
        initial_seq_len = x.size(1)

        # Fix E: tokenize ONCE on un-replicated batch (saves sample_count-1x encoder compute & memory).
        x_tok_pre, x_tok_post = tokenizer.encode(x, half=True)

        # Replicate discrete token IDs and timestamps for parallel sampled trajectories.
        x_tok_pre = x_tok_pre.unsqueeze(1).repeat(1, sample_count, 1).reshape(orig_bsz * sample_count, initial_seq_len)
        x_tok_post = x_tok_post.unsqueeze(1).repeat(1, sample_count, 1).reshape(orig_bsz * sample_count, initial_seq_len)
        x_stamp_rep = x_stamp.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(orig_bsz * sample_count, initial_seq_len, x_stamp.size(2))
        y_stamp_rep = y_stamp.unsqueeze(1).repeat(1, sample_count, 1, 1).reshape(orig_bsz * sample_count, pred_len, y_stamp.size(2))

        batch_size = orig_bsz * sample_count
        total_seq_len = initial_seq_len + pred_len
        full_stamp = torch.cat([x_stamp_rep, y_stamp_rep], dim=1)

        generated_pre = x_tok_pre.new_empty(batch_size, pred_len)
        generated_post = x_tok_post.new_empty(batch_size, pred_len)

        pre_buffer = x_tok_pre.new_zeros(batch_size, max_context)
        post_buffer = x_tok_post.new_zeros(batch_size, max_context)
        buffer_len = min(initial_seq_len, max_context)
        if buffer_len > 0:
            start_idx = max(0, initial_seq_len - max_context)
            pre_buffer[:, :buffer_len] = x_tok_pre[:, start_idx : start_idx + buffer_len]
            post_buffer[:, :buffer_len] = x_tok_post[:, start_idx : start_idx + buffer_len]

        ran = trange if verbose else range
        for i in ran(pred_len):
            current_seq_len = initial_seq_len + i
            window_len = min(current_seq_len, max_context)
            if current_seq_len <= max_context:
                in_pre, in_post = pre_buffer[:, :window_len], post_buffer[:, :window_len]
            else:
                in_pre, in_post = pre_buffer, post_buffer

            c_start = max(0, current_seq_len - max_context)
            current_stamp = full_stamp[:, c_start:current_seq_len, :].contiguous()

            s1_logits, context = model.decode_s1(in_pre, in_post, current_stamp)
            sample_pre = corrected_sample_from_logits(
                s1_logits[:, -1, :], temperature=T, top_k=top_k, top_p=top_p, sample_logits=sample_logits
            )
            s2_logits = model.decode_s2(context, sample_pre)
            sample_post = corrected_sample_from_logits(
                s2_logits[:, -1, :], temperature=T, top_k=top_k, top_p=top_p, sample_logits=sample_logits
            )

            generated_pre[:, i] = sample_pre.squeeze(-1)
            generated_post[:, i] = sample_post.squeeze(-1)

            if current_seq_len < max_context:
                pre_buffer[:, current_seq_len] = sample_pre.squeeze(-1)
                post_buffer[:, current_seq_len] = sample_post.squeeze(-1)
            else:
                pre_buffer.copy_(torch.roll(pre_buffer, shifts=-1, dims=1))
                post_buffer.copy_(torch.roll(post_buffer, shifts=-1, dims=1))
                pre_buffer[:, -1] = sample_pre.squeeze(-1)
                post_buffer[:, -1] = sample_post.squeeze(-1)

        full_pre = torch.cat([x_tok_pre, generated_pre], dim=1)
        full_post = torch.cat([x_tok_post, generated_post], dim=1)
        context_start = max(0, total_seq_len - max_context)
        z = tokenizer.decode(
            [full_pre[:, context_start:total_seq_len].contiguous(), full_post[:, context_start:total_seq_len].contiguous()],
            half=True,
        )
        z = z.reshape(orig_bsz, sample_count, z.size(1), z.size(2)).cpu().numpy()
        mean_preds = np.mean(z, axis=1)
        if return_samples:
            return mean_preds, z
        return mean_preds


class CorrectedKronosPredictor(KronosPredictor):
    """Drop-in replacement for KronosPredictor integrating Fixes B, C, and E."""

    def __init__(self, model: Kronos, tokenizer: KronosTokenizer, device: str | None = None, max_context: int = 512, clip: float = 5.0, fix_cross_attn_eval_causal: bool = False):
        patch_model_attention_masks(model, fix_cross_attn_eval_causal=fix_cross_attn_eval_causal)
        super().__init__(model, tokenizer, device=device, max_context=max_context, clip=clip)

    def generate(
        self,
        x,
        x_stamp,
        y_stamp,
        pred_len: int,
        T: float = 1.0,
        top_k: int | None = 0,
        top_p: float | None = 0.9,
        sample_count: int = 1,
        verbose: bool = False,
        return_samples: bool = False,
        sample_logits: bool = True,
    ):
        x_t = torch.from_numpy(np.asarray(x, dtype=np.float32)).to(self.device)
        xs_t = torch.from_numpy(np.asarray(x_stamp, dtype=np.float32)).to(self.device)
        ys_t = torch.from_numpy(np.asarray(y_stamp, dtype=np.float32)).to(self.device)
        out = corrected_auto_regressive_inference(
            self.tokenizer,
            self.model,
            x_t,
            xs_t,
            ys_t,
            self.max_context,
            pred_len,
            self.clip,
            T,
            top_k,
            top_p,
            sample_count,
            verbose,
            return_samples=return_samples,
            sample_logits=sample_logits,
        )
        if return_samples:
            mean_p, samples = out
            return mean_p[:, -pred_len:, :], samples[:, :, -pred_len:, :]
        return out[:, -pred_len:, :]

    def predict_batch_with_samples(
        self,
        df_list: list[pd.DataFrame],
        x_timestamp_list: list[pd.Series],
        y_timestamp_list: list[pd.Series],
        pred_len: int,
        T: float = 1.0,
        top_k: int | None = 0,
        top_p: float | None = 0.9,
        sample_count: int = 5,
        verbose: bool = False,
        sample_logits: bool = True,
    ) -> tuple[list[pd.DataFrame], np.ndarray]:
        x_list, xs_list, ys_list, means, stds = [], [], [], [], []
        for df, x_ts, y_ts in zip(df_list, x_timestamp_list, y_timestamp_list):
            d = df.copy()
            if self.vol_col not in d.columns:
                d[self.vol_col] = 0.0
                d[self.amt_vol] = 0.0
            if self.amt_vol not in d.columns:
                d[self.amt_vol] = d[self.vol_col] * d[self.price_cols].mean(axis=1)
            x = d[self.price_cols + [self.vol_col, self.amt_vol]].values.astype(np.float32)
            xm, xs = np.mean(x, axis=0), np.std(x, axis=0)
            x_norm = np.clip((x - xm) / (xs + 1e-5), -self.clip, self.clip)
            x_list.append(x_norm)
            xs_list.append(calc_time_stamps(x_ts).values.astype(np.float32))
            ys_list.append(calc_time_stamps(y_ts).values.astype(np.float32))
            means.append(xm)
            stds.append(xs)

        mean_p, samples = self.generate(
            np.stack(x_list, axis=0),
            np.stack(xs_list, axis=0),
            np.stack(ys_list, axis=0),
            pred_len,
            T,
            top_k,
            top_p,
            sample_count,
            verbose,
            return_samples=True,
            sample_logits=sample_logits,
        )
        dfs = []
        denorm_samples = np.empty_like(samples)
        for i in range(len(df_list)):
            scale = stds[i] + 1e-5
            pred_i = mean_p[i] * scale + means[i]
            denorm_samples[i] = samples[i] * scale[None, None, :] + means[i][None, None, :]
            dfs.append(pd.DataFrame(pred_i, columns=self.price_cols + [self.vol_col, self.amt_vol], index=y_timestamp_list[i]))
        return dfs, denorm_samples
