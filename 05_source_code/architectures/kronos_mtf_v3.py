"""Kronos-MTF v3 architectures: fixes per-asset skip bias & redundant correlation inputs.

Reuses BottleneckProj, pairwise_cosine_corr, and count_trainable from kronos_mtf_v2.py.
Changes vs v2:
1. Per-asset skip bias (`asset_skip_bias = Embedding(n_assets, 1)`, zero-init) with
   `skip_logit(..., bias=False)` so BTC and ETH no longer share a single global intercept.
2. `KronosMTFv3CorrTransformer` accepts optional `asset_emb` on the regime token.
3. Clean separation for `AdamW` parameter groups (`build_adamw_param_groups`):
   applies weight_decay ONLY to 2D+ weight matrices — zero decay on LayerNorm, biases,
   embeddings, `tf_embed`, `skip_scale`, `corr_bias_scale`, and `asset_skip_bias`!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from architectures.kronos_mtf_v2 import BottleneckProj, count_trainable, pairwise_cosine_corr


class KronosMTFv3GatedFiLM(nn.Module):
    """V3 correlation-aware, regime-conditioned adaptive fusion with per-asset skip bias."""

    def __init__(
        self,
        tf_dims: dict[str, int],
        n_tab: int = 0,
        proj_dim: int = 48,
        tab_dim: int = 48,
        dropout: float = 0.55,
        noise_std: float = 0.10,
        n_assets: int = 2,
        use_asset_emb: bool = True,
        use_linear_skip: bool = True,
    ):
        super().__init__()
        self.timeframes = tuple(tf_dims.keys())
        self.n_tab = n_tab
        self.use_asset_emb = use_asset_emb
        self.use_linear_skip = use_linear_skip
        k = len(self.timeframes)
        n_pairs = k * (k - 1) // 2 if k >= 2 else 0

        self.projections = nn.ModuleDict(
            {tf: BottleneckProj(tf_dims[tf], proj_dim, dropout=dropout, noise_std=noise_std) for tf in self.timeframes}
        )

        if use_linear_skip:
            raw_tot = sum(tf_dims.values()) + n_tab
            self.skip_drop = nn.Dropout(min(0.6, dropout))
            # bias=False: per-asset intercept is handled cleanly by asset_skip_bias below!
            self.skip_logit = nn.Linear(raw_tot, 1, bias=False)
            self.skip_scale = nn.Parameter(torch.tensor(0.0))  # sigmoid(0)=0.5 init
            self.asset_skip_bias = nn.Embedding(n_assets, 1)
            nn.init.zeros_(self.asset_skip_bias.weight)

        if use_asset_emb:
            self.asset_emb = nn.Embedding(n_assets, 4)

        if n_tab > 0:
            self.tab_enc = nn.Sequential(
                nn.Dropout(min(0.3, dropout * 0.5)),
                nn.Linear(n_tab + (4 if use_asset_emb else 0), tab_dim),
                nn.LayerNorm(tab_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
            )
            gate_in = proj_dim + tab_dim + n_pairs
            self.film = nn.Linear(tab_dim, proj_dim * 2)
        else:
            self.tab_enc = None
            gate_in = proj_dim + n_pairs
            self.film = None

        self.gate = nn.Sequential(
            nn.Linear(gate_in, max(24, proj_dim // 2)),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(24, proj_dim // 2), k),
        )
        # Shared directional head across all K timeframe branches
        self.branch_logits = nn.Linear(proj_dim, 1)

        fused_dim = proj_dim + (tab_dim if n_tab > 0 else 0) + n_pairs + k
        self.fusion_norm = nn.LayerNorm(fused_dim)
        hid = max(32, proj_dim)
        self.head_mlp = nn.Sequential(
            nn.Linear(fused_dim, hid),
            nn.LayerNorm(hid),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.dir_out = nn.Linear(hid, 1)
        self.ret_out = nn.Linear(hid, 1)

    def forward(
        self,
        tf_dict: dict[str, torch.Tensor],
        tab: torch.Tensor | None = None,
        asset_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        zs = [self.projections[tf](tf_dict[tf]) for tf in self.timeframes]
        z_stack = torch.stack(zs, dim=1)
        k = len(self.timeframes)

        if k >= 2:
            sim_flat, sim_mat = pairwise_cosine_corr(z_stack)
        else:
            sim_flat = z_stack.new_zeros((z_stack.size(0), 0))
            sim_mat = None

        z_mean = z_stack.mean(dim=1)
        if self.tab_enc is not None and tab is not None:
            t_in = torch.cat([tab, self.asset_emb(asset_id)], dim=-1) if (self.use_asset_emb and asset_id is not None) else tab
            t_emb = self.tab_enc(t_in)
            gate_ctx = torch.cat([z_mean, t_emb, sim_flat], dim=-1)
        else:
            t_emb = None
            gate_ctx = torch.cat([z_mean, sim_flat], dim=-1)

        weights = F.softmax(self.gate(gate_ctx), dim=-1)
        fused_tf = torch.sum(weights.unsqueeze(-1) * z_stack, dim=1)

        if self.film is not None and t_emb is not None:
            gamma, beta = self.film(t_emb).chunk(2, dim=-1)
            fused_tf = fused_tf * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta

        b_logits = self.branch_logits(z_stack).squeeze(-1)
        parts = [fused_tf, sim_flat, b_logits]
        if t_emb is not None:
            parts.insert(1, t_emb)
        h = self.head_mlp(self.fusion_norm(torch.cat(parts, dim=-1)))
        logit = self.dir_out(h).squeeze(-1)
        ret_pred = self.ret_out(h).squeeze(-1)

        if self.use_linear_skip:
            raw_parts = [tf_dict[tf] for tf in self.timeframes]
            if self.n_tab > 0 and tab is not None:
                raw_parts.append(tab)
            raw_cat = self.skip_drop(torch.cat(raw_parts, dim=-1))
            skip_val = self.skip_logit(raw_cat).squeeze(-1)
            if asset_id is not None:
                skip_val = skip_val + self.asset_skip_bias(asset_id).squeeze(-1)
            logit = logit + torch.sigmoid(self.skip_scale) * skip_val

        return {
            "logit": logit,
            "ret_pred": ret_pred,
            "weights": weights,
            "branch_logits": b_logits,
            "sim_mat": sim_mat,
        }


class KronosMTFv3CorrTransformer(nn.Module):
    """V3 1-layer Transformer with UNDECAYED correlation-bias scalars & per-asset skip bias."""

    def __init__(
        self,
        tf_dims: dict[str, int],
        n_tab: int = 0,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.55,
        noise_std: float = 0.10,
        n_assets: int = 2,
        use_asset_emb: bool = True,
        use_linear_skip: bool = True,
    ):
        super().__init__()
        self.timeframes = tuple(tf_dims.keys())
        self.n_tab = n_tab
        self.n_heads = n_heads
        self.d_model = d_model
        self.use_asset_emb = use_asset_emb
        self.use_linear_skip = use_linear_skip
        k = len(self.timeframes)
        n_tokens = k + (1 if n_tab > 0 else 0)

        self.projections = nn.ModuleDict(
            {tf: BottleneckProj(tf_dims[tf], d_model, dropout=dropout, noise_std=noise_std) for tf in self.timeframes}
        )
        if use_asset_emb:
            self.asset_emb = nn.Embedding(n_assets, 4)
        if n_tab > 0:
            self.tab_proj = BottleneckProj(n_tab + (4 if use_asset_emb else 0), d_model, dropout=dropout * 0.7, noise_std=noise_std * 0.5)
        else:
            self.tab_proj = None

        self.tf_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        # Non-zero-decay bug FIXED in build_adamw_param_groups (wd=0.0!)
        self.corr_bias_scale = nn.Parameter(torch.zeros(n_heads))

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )
        self.pool_score = nn.Linear(d_model, 1)
        self.head_norm = nn.LayerNorm(d_model)
        self.dir_out = nn.Linear(d_model, 1)
        self.ret_out = nn.Linear(d_model, 1)

        if use_linear_skip:
            raw_tot = sum(tf_dims.values()) + n_tab
            self.skip_drop = nn.Dropout(min(0.6, dropout))
            self.skip_logit = nn.Linear(raw_tot, 1, bias=False)
            self.skip_scale = nn.Parameter(torch.tensor(0.0))
            self.asset_skip_bias = nn.Embedding(n_assets, 1)
            nn.init.zeros_(self.asset_skip_bias.weight)

    def forward(
        self,
        tf_dict: dict[str, torch.Tensor],
        tab: torch.Tensor | None = None,
        asset_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        toks = [self.projections[tf](tf_dict[tf]) for tf in self.timeframes]
        if self.tab_proj is not None and tab is not None:
            t_in = torch.cat([tab, self.asset_emb(asset_id)], dim=-1) if (self.use_asset_emb and asset_id is not None) else tab
            toks.append(self.tab_proj(t_in))
        x = torch.stack(toks, dim=1) + self.tf_embed
        bsz, n_tok, _ = x.shape

        xn_cos = F.normalize(x, dim=-1)
        corr_mat = torch.bmm(xn_cos, xn_cos.transpose(1, 2))

        h = self.norm1(x)
        hd = self.d_model // self.n_heads
        qkv = self.qkv(h).view(bsz, n_tok, 3, self.n_heads, hd).permute(2, 0, 3, 1, 4)
        q, k_t, v = qkv[0], qkv[1], qkv[2]
        attn = torch.matmul(q, k_t.transpose(-2, -1)) / math.sqrt(hd)
        attn = attn + self.corr_bias_scale.view(1, self.n_heads, 1, 1) * corr_mat.unsqueeze(1)
        attn_w = self.attn_drop(F.softmax(attn, dim=-1))
        out = torch.matmul(attn_w, v).transpose(1, 2).contiguous().view(bsz, n_tok, self.d_model)
        x = x + self.out_proj(out)
        x = x + self.ffn(self.norm2(x))

        pw = F.softmax(self.pool_score(x).squeeze(-1), dim=-1)
        pooled = self.head_norm(torch.sum(pw.unsqueeze(-1) * x, dim=1))
        logit = self.dir_out(pooled).squeeze(-1)
        ret_pred = self.ret_out(pooled).squeeze(-1)

        if self.use_linear_skip:
            raw_parts = [tf_dict[tf] for tf in self.timeframes]
            if self.n_tab > 0 and tab is not None:
                raw_parts.append(tab)
            raw_cat = self.skip_drop(torch.cat(raw_parts, dim=-1))
            skip_val = self.skip_logit(raw_cat).squeeze(-1)
            if asset_id is not None:
                skip_val = skip_val + self.asset_skip_bias(asset_id).squeeze(-1)
            logit = logit + torch.sigmoid(self.skip_scale) * skip_val

        return {
            "logit": logit,
            "ret_pred": ret_pred,
            "weights": pw[:, : len(self.timeframes)],
            "attn_matrix": attn_w.mean(dim=1),
        }


def build_adamw_param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Split parameters so ONLY 2D+ Linear weights receive weight decay.

    Biases, LayerNorm/RMSNorm weights, Embeddings, `tf_embed`, `skip_scale`,
    `corr_bias_scale`, and `asset_skip_bias` get weight_decay = 0.0!
    """
    decay, no_decay = [], []
    no_decay_keywords = ("bias", "norm", "emb", "skip_scale", "corr_bias_scale")
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or any(k in name.lower() for k in no_decay_keywords):
            no_decay.append(p)
        else:
            decay.append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


__all__ = [
    "KronosMTFv3GatedFiLM",
    "KronosMTFv3CorrTransformer",
    "build_adamw_param_groups",
    "count_trainable",
]
