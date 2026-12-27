"""Automated data leakage verification tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_ROOT = Path(r"D:\kronons ann\research\src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from preprocessing.build_datasets import (  # noqa: E402
    MTFConfig,
    assign_purged_chronological_splits,
    build_causal_index,
    extract_window_and_stamps,
)
from data.collect_binance import resample_causal_ohlcv  # noqa: E402


def _make_synth_5m(n_days: int = 120, spike_after: str | None = None) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n_days * 288, freq="5min", tz="UTC")
    rng = np.random.default_rng(7)
    close = 50000.0 * np.exp(np.cumsum(rng.normal(0, 0.001, len(ts))))
    if spike_after is not None:
        mask = ts >= pd.Timestamp(spike_after)
        close[mask] *= 10.0
    op = np.roll(close, 1)
    op[0] = close[0]
    hi = np.maximum(op, close) * 1.001
    lo = np.minimum(op, close) * 0.999
    vol = rng.uniform(10, 50, len(ts))
    df = pd.DataFrame(
        {
            "open_time": ts,
            "bar_end_utc": ts + pd.Timedelta(minutes=5),
            "open_time_ms": ts.as_unit("ms").astype("int64"),
            "close_time_ms": (ts + pd.Timedelta(minutes=5)).as_unit("ms").astype("int64") - 1,
            "open": op,
            "high": hi,
            "low": lo,
            "close": close,
            "volume": vol,
            "quote_volume": vol * close,
            "amount": vol * close,
            "num_trades": np.full(len(ts), 100, dtype=np.int64),
            "taker_buy_base_vol": vol * 0.5,
            "taker_buy_quote_vol": vol * close * 0.5,
            "is_complete": True,
        }
    )
    return df


def test_future_perturbation_cannot_change_input_normalization() -> None:
    df_a = _make_synth_5m(110, spike_after=None)
    df_b = _make_synth_5m(110, spike_after="2025-04-15T00:00:00Z")
    # Pick a forecast timestamp before the future perturbation
    t_idx = int((df_a["bar_end_utc"] == pd.Timestamp("2025-04-14T12:00:00Z")).idxmax())
    xa, sa, ma, stda = extract_window_and_stamps(df_a, t_idx, 256)
    xb, sb, mb, stdb = extract_window_and_stamps(df_b, t_idx, 256)
    assert np.array_equal(xa, xb)
    assert np.array_equal(sa, sb)
    assert np.array_equal(ma, mb)
    assert np.array_equal(stda, stdb)


def test_no_split_target_overlap() -> None:
    df = _make_synth_5m(130)
    b1h, _ = resample_causal_ohlcv(df, "1h", 12)
    b2h, _ = resample_causal_ohlcv(df, "2h", 24)
    b1d, _ = resample_causal_ohlcv(df, "1D", 288)
    cfg = MTFConfig(lookback_5m=256, lookback_1h=128, lookback_2h=96, lookback_1d=90, forecast_start_utc="2025-04-05T00:00:00Z")
    idx = build_causal_index(df, b1h, b2h, b1d, cfg, "SYNTH")
    sp, meta = assign_purged_chronological_splits(idx, 0.70, 0.15)
    tr = sp[sp["split"] == "train"]
    va = sp[sp["split"] == "val"]
    te = sp[sp["split"] == "test"]
    assert tr["target_time_utc"].max() <= va["forecast_time_utc"].min()
    assert va["target_time_utc"].max() <= te["forecast_time_utc"].min()
    assert tr["forecast_time_utc"].max() < va["forecast_time_utc"].min()
    assert va["forecast_time_utc"].max() < te["forecast_time_utc"].min()
    assert meta["counts"]["train"] > 0 and meta["counts"]["val"] > 0 and meta["counts"]["test"] > 0


def test_real_dataset_no_leakage_if_built() -> None:
    proc = Path(r"D:\kronons ann\research\data\processed")
    for sym in ("BTCUSDT", "ETHUSDT"):
        idx_p = proc / f"{sym}_mtf_index.parquet"
        if not idx_p.exists():
            continue
        df = pd.read_parquet(idx_p)
        tr = df[df["split"] == "train"]
        va = df[df["split"] == "val"]
        te = df[df["split"] == "test"]
        assert (df["bar_end_1h_utc"] <= df["forecast_time_utc"]).all()
        assert (df["bar_end_2h_utc"] <= df["forecast_time_utc"]).all()
        assert (df["bar_end_1d_utc"] <= df["forecast_time_utc"]).all()
        assert tr["target_time_utc"].max() <= va["forecast_time_utc"].min()
        assert va["target_time_utc"].max() <= te["forecast_time_utc"].min()
        assert df["forecast_time_utc"].min() >= pd.Timestamp("2024-07-01T00:00:00Z")
