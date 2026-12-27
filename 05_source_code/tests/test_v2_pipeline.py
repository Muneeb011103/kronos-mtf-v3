"""Regression & leakage tests for Kronos-MTF v2 datasets and architectures."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(r"D:\kronons ann\research\src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from architectures.kronos_mtf_v2 import (  # noqa: E402
    KronosMTFv2CorrTransformer,
    KronosMTFv2GatedFiLM,
    KronosMTFv2LinearSkip,
    count_trainable,
)
from preprocessing.build_datasets_v2 import compute_5m_causal_panel  # noqa: E402


def test_v2_panel_strictly_causal_under_future_shock() -> None:
    """Changing future bars (> t) must NEVER change any v2 feature at or before t."""
    n = 2500
    rng = np.random.default_rng(7)
    price = 50000.0 * np.exp(np.cumsum(rng.normal(0, 0.001, size=n)))
    df = pd.DataFrame({
        "open": price * (1 + rng.normal(0, 0.0005, size=n)),
        "high": price * (1 + np.abs(rng.normal(0, 0.002, size=n))),
        "low": price * (1 - np.abs(rng.normal(0, 0.002, size=n))),
        "close": price,
        "volume": rng.uniform(10, 100, size=n),
        "quote_volume": price * rng.uniform(10, 100, size=n),
        "taker_buy_base_vol": rng.uniform(4, 50, size=n),
        "num_trades": rng.integers(100, 1000, size=n).astype(float),
    })
    df_shock = df.copy()
    cut = 2100
    df_shock.loc[cut + 1 :, ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base_vol"]] *= 10.0

    p1 = compute_5m_causal_panel(df).iloc[2016 : cut + 1]
    p2 = compute_5m_causal_panel(df_shock).iloc[2016 : cut + 1]
    assert not p1.isna().any().any() and not p2.isna().any().any()
    diff = np.abs(p1.to_numpy() - p2.to_numpy()).max()
    assert diff == 0.0, f"Future leakage detected in v2 panel: max diff={diff}"


def test_v2_architectures_shapes_and_param_budget() -> None:
    tfs = {tf: 512 for tf in ("5m", "15m", "30m", "1h", "2h", "4h", "1d")}
    bsz, n_tab = 8, 100
    tf_d = {tf: torch.randn(bsz, 512) for tf in tfs}
    tab = torch.randn(bsz, n_tab)
    aid = torch.randint(0, 2, (bsz,))

    for cls, kw in [
        (KronosMTFv2LinearSkip, {"use_asset_emb": True}),
        (KronosMTFv2GatedFiLM, {"proj_dim": 48, "tab_dim": 48, "use_asset_emb": True}),
        (KronosMTFv2CorrTransformer, {"d_model": 64, "n_heads": 4}),
    ]:
        m = cls(tfs, n_tab=n_tab, **kw)
        n_p = count_trainable(m)
        assert n_p < 1_000_000, f"{cls.__name__} exceeded 1M budget: {n_p:,}"
        out = m(tf_d, tab, aid)
        assert out["logit"].shape == (bsz,)
        assert out["ret_pred"].shape == (bsz,)
        assert torch.isfinite(out["logit"]).all()
        if "weights" in out:
            ws = out["weights"]
            assert ws.shape == (bsz, len(tfs))
            if cls is KronosMTFv2CorrTransformer:
                assert (ws >= 0).all() and (ws.sum(dim=-1) <= 1.0 + 1e-5).all()
            else:
                assert torch.allclose(ws.sum(dim=-1), torch.ones(bsz), atol=1e-5)


def test_v2_real_dataset_alignment_if_built() -> None:
    p = Path(r"D:\kronons ann\research\data\processed\BTCUSDT_mtf_v2_index.parquet")
    if not p.exists():
        return
    df = pd.read_parquet(p)
    for col in ("bar_end_15m_utc", "bar_end_30m_utc", "bar_end_1h_utc", "bar_end_2h_utc", "bar_end_4h_utc", "bar_end_1d_utc"):
        assert (df[col] <= df["forecast_time_utc"]).all(), f"Causal violation in {col}"
