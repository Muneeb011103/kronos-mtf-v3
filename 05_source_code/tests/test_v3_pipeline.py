"""Tests for Kronos-MTF v3 architectures, AdamW param groups, and zero-decay guarantees."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(r"D:\kronons ann\research\src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import torch  # noqa: E402

from architectures.kronos_mtf_v3 import (  # noqa: E402
    KronosMTFv3CorrTransformer,
    KronosMTFv3GatedFiLM,
    build_adamw_param_groups,
    count_trainable,
)


def test_v3_param_groups_zero_decay_on_norms_biases_scalars() -> None:
    tfs = {tf: 832 for tf in ("5m", "15m", "30m", "1h", "2h", "4h", "1d")}
    m = KronosMTFv3CorrTransformer(tfs, n_tab=164, d_model=64, n_heads=4)
    groups = build_adamw_param_groups(m, weight_decay=0.5)
    assert len(groups) == 2
    assert groups[0]["weight_decay"] == 0.5
    assert groups[1]["weight_decay"] == 0.0

    no_decay_ids = {id(p) for p in groups[1]["params"]}
    for must_zero in (m.corr_bias_scale, m.skip_scale, m.tf_embed, m.asset_skip_bias.weight, m.norm1.weight, m.norm1.bias, m.dir_out.bias):
        assert id(must_zero) in no_decay_ids, "Expected weight_decay=0.0 on norm/bias/scalar/embedding"


def test_v3_shapes_and_param_budget_for_small_and_base() -> None:
    for d in (512, 832):
        tfs = {tf: d for tf in ("5m", "15m", "30m", "1h", "2h", "4h", "1d")}
        x = {tf: torch.randn(6, d) for tf in tfs}
        tab = torch.randn(6, 56)
        aid = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        for cls, kw in [
            (KronosMTFv3GatedFiLM, {"proj_dim": 48, "tab_dim": 48}),
            (KronosMTFv3CorrTransformer, {"d_model": 64, "n_heads": 4}),
        ]:
            m = cls(tfs, n_tab=56, **kw)
            n_p = count_trainable(m)
            assert n_p < 1_000_000, f"{cls.__name__} d={d} exceeded 1M: {n_p:,}"
            out = m(x, tab, aid)
            assert out["logit"].shape == (6,)
            assert torch.isfinite(out["logit"]).all()
            assert out["weights"].shape == (6, 7)
