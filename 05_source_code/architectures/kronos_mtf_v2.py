"""Kronos-MTF v2 architectures: correlation-aware, regime-conditioned, direction-first.

Key fixes over v1 (kronos_mtf.py), driven by train/val diagnosis:
1. Bottleneck projections (proj_dim=32..64 instead of 256) + high dropout/feature-dropout
   to stop epoch-1 overfitting on noisy financial embeddings.
2. Explicit pairwise cross-timeframe cosine-correlation matrix fed into gating/attention.
3. Market-regime FiLM conditioning (order-flow, vol-normalized returns, range position,
   cross-asset BTC<->ETH features, and Kronos s1-logit entropy/confidence).
4. Dual multi-task output: primary UP/DOWN direction logit (BCE / label-smoothed /
   magnitude-weighted loss) + auxiliary clipped vol-normalized return head.
5. Residual linear skip path for LogReg-level variance control in low-SNR markets.

All default configs stay well under the proposal's < 1,000,000 trainable parameter budget.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureDropout(nn.Module):
    """Drops random feature dimensions with spatial-style scaling during training."""

    def __init__(self, p: float = 0.2):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p <= 0.0:
            return x
        return F.dropout(x, p=self.p, training=True)


class BottleneckProj(nn.Module):
    def __init__(self, d_in: int, d_out: int, dropout: float = 0.5, noise_std: float = 0.05):
        super().__init__()
        self.noise_std = noise_std
        self.in_drop = FeatureDropout(min(0.4, dropout * 0.5))
        self.net = nn.Sequential(
            nn.Linear(d_in, d_out),
            nn.LayerNorm(d_out),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.noise_std
        x = self.in_drop(x)
        return self.net(x)


def pairwise_cosine_corr(z_stack: torch.Tensor) -> torch.Tensor:
    """Compute flattened upper-triangle pairwise cosine similarity across K timeframes.

    Args:
        z_stack: [B, K, D]
    Returns:
        sim_flat: [B, K*(K-1)//2], sim_mat: [B, K, K]
    """
    zn = F.normalize(z_stack, dim=-1)
    sim_mat = torch.bmm(zn, zn.transpose(1, 2))  # [B, K, K] in [-1, 1]
    k = z_stack.size(1)
    tri_idx = torch.triu_indices(k, k, offset=1, device=z_stack.device)
    sim_flat = sim_mat[:, tri_idx[0], tri_idx[1]]
    return sim_flat, sim_mat


class KronosMTFv2LinearSkip(nn.Module):
    """Regularized direction-first linear probe (isolates loss + TF expansion cleanly)."""

    def __init__(
        self,
        tf_dims: dict[str, int],
        n_tab: int = 0,
        n_assets: int = 2,
        dropout: float = 0.3,
        noise_std: float = 0.05,
        use_asset_emb: bool = False,
    ):
        super().__init__()
        self.timeframes = tuple(tf_dims.keys())
        self.n_tab = n_tab
        self.use_asset_emb = use_asset_emb
        self.noise_std = noise_std
        self.drop = nn.Dropout(dropout)
        tot_in = sum(tf_dims.values()) + n_tab + (2 if use_asset_emb else 0)
        if use_asset_emb:
            self.asset_emb = nn.Embedding(n_assets, 2)
        self.dir_head = nn.Linear(tot_in, 1)
        self.ret_head = nn.Linear(tot_in, 1)

    def forward(
        self,
        tf_dict: dict[str, torch.Tensor],
        tab: torch.Tensor | None = None,
        asset_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        parts = [tf_dict[tf] for tf in self.timeframes]
        if self.n_tab > 0 and tab is not None:
            parts.append(tab)
        x = torch.cat(parts, dim=-1)
        if self.training and self.noise_std > 0.0:
            x = x + torch.randn_like(x) * self.noise_std
        x = self.drop(x)
        if self.use_asset_emb and asset_id is not None:
            x = torch.cat([x, self.asset_emb(asset_id)], dim=-1)
        return {
            "logit": self.dir_head(x).squeeze(-1),
            "ret_pred": self.ret_head(x).squeeze(-1),
        }


class KronosMTFv2GatedFiLM(nn.Module):
    """Cross-TF correlation + FiLM regime-conditioned adaptive fusion + linear residual skip."""

    def __init__(
        self,
        tf_dims: dict[str, int],
        n_tab: int = 0,
        proj_dim: int = 48,
        tab_dim: int = 48,
        dropout: float = 0.5,
        noise_std: float = 0.08,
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
        # Raw linear skip over concatenated TF vectors (stabilizes low-SNR optimization!)
        raw_tot = sum(tf_dims.values()) + n_tab
        if use_linear_skip:
            self.skip_drop = nn.Dropout(min(0.6, dropout))
            self.skip_logit = nn.Linear(raw_tot, 1)
            self.skip_scale = nn.Parameter(torch.tensor(0.5))

        # Market-regime / order-flow / cross-asset encoder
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

        if use_asset_emb:
            self.asset_emb = nn.Embedding(n_assets, 4)

        # Correlation-aware adaptive gate producing weights over K timeframes
        self.gate = nn.Sequential(
            nn.Linear(gate_in, max(24, proj_dim // 2)),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(max(24, proj_dim // 2), k),
        )
        # Also per-branch directional logits for disagreement/auxiliary supervision
        self.branch_logits = nn.Linear(proj_dim, 1)

        fused_dim = proj_dim + (tab_dim if n_tab > 0 else 0) + n_pairs + k
        self.fusion_norm = nn.LayerNorm(fused_dim)
        self.head_mlp = nn.Sequential(
            nn.Linear(fused_dim, max(32, proj_dim)),
            nn.LayerNorm(max(32, proj_dim)),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        hid = max(32, proj_dim)
        self.dir_out = nn.Linear(hid, 1)
        self.ret_out = nn.Linear(hid, 1)

    def forward(
        self,
        tf_dict: dict[str, torch.Tensor],
        tab: torch.Tensor | None = None,
        asset_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        zs = [self.projections[tf](tf_dict[tf]) for tf in self.timeframes]
        z_stack = torch.stack(zs, dim=1)  # [B, K, P]
        k = len(self.timeframes)

        # Pairwise cross-timeframe cosine correlations (using projected normalized vectors)
        if k >= 2:
            sim_flat, sim_mat = pairwise_cosine_corr(z_stack)
        else:
            sim_flat = z_stack.new_zeros((z_stack.size(0), 0))
            sim_mat = None

        z_mean = z_stack.mean(dim=1)  # [B, P]
        if self.tab_enc is not None and tab is not None:
            t_in = torch.cat([tab, self.asset_emb(asset_id)], dim=-1) if (self.use_asset_emb and asset_id is not None) else tab
            t_emb = self.tab_enc(t_in)
            gate_ctx = torch.cat([z_mean, t_emb, sim_flat], dim=-1)
        else:
            t_emb = None
            gate_ctx = torch.cat([z_mean, sim_flat], dim=-1)

        weights = F.softmax(self.gate(gate_ctx), dim=-1)  # [B, K]
        fused_tf = torch.sum(weights.unsqueeze(-1) * z_stack, dim=1)  # [B, P]

        # FiLM modulation: market regime scales/shifts the fused Kronos representation
        if self.film is not None and t_emb is not None:
            gamma, beta = self.film(t_emb).chunk(2, dim=-1)
            fused_tf = fused_tf * (1.0 + 0.5 * torch.tanh(gamma)) + 0.5 * beta

        b_logits = self.branch_logits(z_stack).squeeze(-1)  # [B, K]
        parts = [fused_tf, sim_flat, b_logits]
        if t_emb is not None:
            parts.insert(1, t_emb)
        fused = self.fusion_norm(torch.cat(parts, dim=-1))
        h = self.head_mlp(fused)
        logit = self.dir_out(h).squeeze(-1)
        ret_pred = self.ret_out(h).squeeze(-1)

        if self.use_linear_skip:
            raw_parts = [tf_dict[tf] for tf in self.timeframes]
            if self.n_tab > 0 and tab is not None:
                raw_parts.append(tab)
            raw_cat = self.skip_drop(torch.cat(raw_parts, dim=-1))
            logit = logit + torch.sigmoid(self.skip_scale) * self.skip_logit(raw_cat).squeeze(-1)

        return {
            "logit": logit,
            "ret_pred": ret_pred,
            "weights": weights,
            "branch_logits": b_logits,
            "sim_mat": sim_mat,
        }


class KronosMTFv2CorrTransformer(nn.Module):
    """1-layer Pre-Norm Transformer over K timeframes + regime token with explicit correlation bias."""

    def __init__(
        self,
        tf_dims: dict[str, int],
        n_tab: int = 0,
        d_model: int = 64,
        n_heads: int = 4,
        dropout: float = 0.5,
        noise_std: float = 0.08,
        use_linear_skip: bool = True,
    ):
        super().__init__()
        self.timeframes = tuple(tf_dims.keys())
        self.n_tab = n_tab
        self.n_heads = n_heads
        self.d_model = d_model
        self.use_linear_skip = use_linear_skip
        k = len(self.timeframes)
        n_tokens = k + (1 if n_tab > 0 else 0)

        self.projections = nn.ModuleDict(
            {tf: BottleneckProj(tf_dims[tf], d_model, dropout=dropout, noise_std=noise_std) for tf in self.timeframes}
        )
        if n_tab > 0:
            self.tab_proj = BottleneckProj(n_tab, d_model, dropout=dropout * 0.7, noise_std=noise_std * 0.5)
        else:
            self.tab_proj = None

        self.tf_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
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
            self.skip_logit = nn.Linear(raw_tot, 1)
            self.skip_scale = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        tf_dict: dict[str, torch.Tensor],
        tab: torch.Tensor | None = None,
        asset_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        toks = [self.projections[tf](tf_dict[tf]) for tf in self.timeframes]
        if self.tab_proj is not None and tab is not None:
            toks.append(self.tab_proj(tab))
        x = torch.stack(toks, dim=1) + self.tf_embed  # [B, T, D]
        bsz, n_tok, _ = x.shape

        # Compute explicit cosine correlation bias between tokens (learns whether to attend to agreeing or disagreeing TFs!)
        xn_cos = F.normalize(x, dim=-1)
        corr_mat = torch.bmm(xn_cos, xn_cos.transpose(1, 2))  # [B, T, T]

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

        pw = F.softmax(self.pool_score(x).squeeze(-1), dim=-1)  # [B, T]
        pooled = self.head_norm(torch.sum(pw.unsqueeze(-1) * x, dim=1))
        logit = self.dir_out(pooled).squeeze(-1)
        ret_pred = self.ret_out(pooled).squeeze(-1)

        if self.use_linear_skip:
            raw_parts = [tf_dict[tf] for tf in self.timeframes]
            if self.n_tab > 0 and tab is not None:
                raw_parts.append(tab)
            raw_cat = self.skip_drop(torch.cat(raw_parts, dim=-1))
            logit = logit + torch.sigmoid(self.skip_scale) * self.skip_logit(raw_cat).squeeze(-1)

        return {
            "logit": logit,
            "ret_pred": ret_pred,
            "weights": pw[:, : len(self.timeframes)],
            "attn_matrix": attn_w.mean(dim=1),
        }


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
