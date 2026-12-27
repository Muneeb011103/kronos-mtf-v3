"""Kronos-MTF neural forecasting head architectures (E3, E4, E5, E6).

All architectures operate on pooled hidden representations extracted from the
frozen pretrained Kronos-small backbone (d_model = 512, 24,741,376 params; tokenizer 3,958,042 params).
Every model predicts the identical next 1-hour log return r(t) = ln(Close(t+1h)/Close(t)).

Parameter budget target: < 1,000,000 trainable parameters (default configs are ~200K–600K).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

TIMEFRAMES = ("5m", "1h", "2h", "1d")


class ProjectionBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SingleTimeframeANN(nn.Module):
    """E3 (and single-TF ablations): Frozen Kronos representation -> MLP -> return."""

    def __init__(self, d_in: int = 512, hidden_dim: int = 256, dropout: float = 0.1, tf_index: int = 0):
        super().__init__()
        self.tf_index = tf_index
        self.proj = ProjectionBlock(d_in, hidden_dim, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_dict: dict[str, torch.Tensor] | torch.Tensor, **kwargs) -> dict[str, torch.Tensor]:
        if isinstance(x_dict, dict):
            tf_key = TIMEFRAMES[self.tf_index]
            h = x_dict[tf_key]
        else:
            h = x_dict
        z = self.proj(h)
        pred = self.mlp(z).squeeze(-1)
        return {"pred": pred}


class MultiTimeframeConcatANN(nn.Module):
    """E4 (and multi-TF concat ablations): Project per TF -> concat -> MLP -> return."""

    def __init__(
        self,
        d_in: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        timeframes: tuple[str, ...] = TIMEFRAMES,
        proj_dim: int | None = None,
    ):
        super().__init__()
        self.timeframes = tuple(timeframes)
        self.proj_dim = proj_dim if proj_dim is not None else max(64, hidden_dim // 2)
        self.projections = nn.ModuleDict({tf: ProjectionBlock(d_in, self.proj_dim, dropout) for tf in self.timeframes})
        concat_dim = self.proj_dim * len(self.timeframes)
        self.head = nn.Sequential(
            nn.Linear(concat_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        zs = [self.projections[tf](x_dict[tf]) for tf in self.timeframes]
        h = torch.cat(zs, dim=-1)
        pred = self.head(h).squeeze(-1)
        return {"pred": pred}


class KronosMTFAdaptiveFusion(nn.Module):
    """E5 (primary proposed Kronos-MTF): Adaptive softmax-weighted neural fusion.

    For each timeframe i in timeframes:
        z_i = Projection_i(h_i)             [B, proj_dim]
        s_i = ScoreMLP_i(z_i)               [B, 1]   (or shared context-aware scorer)
        alpha = softmax([s_1, ..., s_K])    [B, K]
        F = sum_i alpha_i * z_i             [B, proj_dim]
        r_hat = PredictionHead(F)           [B]
    """

    def __init__(
        self,
        d_in: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        timeframes: tuple[str, ...] = TIMEFRAMES,
        gate_mode: str = "per_branch",
        use_residual_mean: bool = False,
        gate_temperature: float = 1.0,
    ):
        super().__init__()
        self.timeframes = tuple(timeframes)
        self.gate_mode = gate_mode
        self.use_residual_mean = use_residual_mean
        self.gate_temperature = gate_temperature

        self.projections = nn.ModuleDict({tf: ProjectionBlock(d_in, hidden_dim, dropout) for tf in self.timeframes})
        gate_hid = max(32, hidden_dim // 4)
        if gate_mode == "per_branch":
            self.scorers = nn.ModuleDict(
                {
                    tf: nn.Sequential(
                        nn.Linear(hidden_dim, gate_hid),
                        nn.GELU(),
                        nn.Dropout(dropout),
                        nn.Linear(gate_hid, 1),
                    )
                    for tf in self.timeframes
                }
            )
            self.context_gate = None
        elif gate_mode == "joint_context":
            self.scorers = None
            self.context_gate = nn.Sequential(
                nn.Linear(hidden_dim * len(self.timeframes), gate_hid * 2),
                nn.LayerNorm(gate_hid * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(gate_hid * 2, len(self.timeframes)),
            )
        else:
            raise ValueError(f"Unknown gate_mode: {gate_mode}")

        self.norm_fused = nn.LayerNorm(hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        zs = [self.projections[tf](x_dict[tf]) for tf in self.timeframes]
        z_stack = torch.stack(zs, dim=1)  # [B, K, H]

        if self.gate_mode == "per_branch":
            scores = torch.cat([self.scorers[tf](z) for tf, z in zip(self.timeframes, zs)], dim=-1)  # [B, K]
        else:
            scores = self.context_gate(torch.cat(zs, dim=-1))

        weights = F.softmax(scores / self.gate_temperature, dim=-1)  # [B, K]
        fused = torch.sum(weights.unsqueeze(-1) * z_stack, dim=1)  # [B, H]
        if self.use_residual_mean:
            fused = fused + z_stack.mean(dim=1)
        fused = self.norm_fused(fused)
        pred = self.head(fused).squeeze(-1)
        return {"pred": pred, "weights": weights}


class KronosMTFCrossAttention(nn.Module):
    """E6a: Standard PyTorch MultiheadAttention over the K timeframe tokens."""

    def __init__(
        self,
        d_in: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        n_heads: int = 4,
        timeframes: tuple[str, ...] = TIMEFRAMES,
    ):
        super().__init__()
        self.timeframes = tuple(timeframes)
        self.projections = nn.ModuleDict({tf: ProjectionBlock(d_in, hidden_dim, dropout) for tf in self.timeframes})
        self.tf_embed = nn.Parameter(torch.randn(1, len(self.timeframes), hidden_dim) * 0.02)
        self.attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.pool_score = nn.Linear(hidden_dim, 1)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        tokens = torch.stack([self.projections[tf](x_dict[tf]) for tf in self.timeframes], dim=1) + self.tf_embed
        attn_out, attn_w = self.attn(tokens, tokens, tokens, need_weights=True, average_attn_weights=True)
        tokens = self.norm1(tokens + attn_out)
        tokens = self.norm2(tokens + self.ffn(tokens))
        pool_w = F.softmax(self.pool_score(tokens).squeeze(-1), dim=-1)  # [B, K]
        fused = torch.sum(pool_w.unsqueeze(-1) * tokens, dim=1)
        pred = self.head(fused).squeeze(-1)
        return {"pred": pred, "weights": pool_w, "attn_matrix": attn_w}


class KronosMTFDisagreementFusion(nn.Module):
    """E6b: Adaptive fusion augmented with explicit inter-timeframe disagreement features.

    Auxiliary branch forecasts r_i from each timeframe representation z_i, plus pairwise
    representation cosine-distance & prediction-spread statistics fed into the gate and head.
    """

    def __init__(
        self,
        d_in: int = 512,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        timeframes: tuple[str, ...] = TIMEFRAMES,
    ):
        super().__init__()
        self.timeframes = tuple(timeframes)
        k = len(self.timeframes)
        self.projections = nn.ModuleDict({tf: ProjectionBlock(d_in, hidden_dim, dropout) for tf in self.timeframes})
        self.branch_heads = nn.ModuleDict({tf: nn.Linear(hidden_dim, 1) for tf in self.timeframes})

        # Disagreement stats: K branch preds, mean, std, range, pairwise L2 dists (K*(K-1)/2)
        n_pairs = k * (k - 1) // 2
        disagree_dim = k + 3 + n_pairs
        gate_hid = max(32, hidden_dim // 4)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * k + disagree_dim, gate_hid * 2),
            nn.LayerNorm(gate_hid * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gate_hid * 2, k),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + disagree_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        zs = [self.projections[tf](x_dict[tf]) for tf in self.timeframes]
        z_stack = torch.stack(zs, dim=1)  # [B, K, H]
        b_preds = torch.cat([self.branch_heads[tf](z) for tf, z in zip(self.timeframes, zs)], dim=-1)  # [B, K]

        b_mean = b_preds.mean(dim=-1, keepdim=True)
        b_std = b_preds.std(dim=-1, unbiased=False, keepdim=True)
        b_rng = b_preds.max(dim=-1, keepdim=True).values - b_preds.min(dim=-1, keepdim=True).values

        z_norm = F.normalize(z_stack, dim=-1)
        pair_dists = []
        k = len(self.timeframes)
        for i in range(k):
            for j in range(i + 1, k):
                cos_dist = (1.0 - (z_norm[:, i] * z_norm[:, j]).sum(dim=-1, keepdim=True)).clamp(0.0, 2.0)
                pair_dists.append(cos_dist)

        disagree = torch.cat([b_preds, b_mean, b_std, b_rng] + pair_dists, dim=-1)
        scores = self.gate(torch.cat([torch.cat(zs, dim=-1), disagree], dim=-1))
        weights = F.softmax(scores, dim=-1)
        fused = torch.sum(weights.unsqueeze(-1) * z_stack, dim=1)
        pred = self.head(torch.cat([fused, disagree], dim=-1)).squeeze(-1)
        return {"pred": pred, "weights": weights, "branch_preds": b_preds}


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
