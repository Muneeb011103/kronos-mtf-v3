"""Timeframe aggregation and causal boundary alignment tests (incl. 10:35 UTC example)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC_ROOT = Path(r"D:\kronons ann\research\src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from data.collect_binance import resample_causal_ohlcv  # noqa: E402
from preprocessing.build_datasets import MTFConfig, build_causal_index  # noqa: E402


def _make_bars(periods: int, start: str = "2025-01-01T00:00:00Z") -> pd.DataFrame:
    ts = pd.date_range(start, periods=periods, freq="5min", tz="UTC")
    vals = np.arange(1, periods + 1, dtype=np.float64) + 100.0
    return pd.DataFrame(
        {
            "open_time": ts,
            "bar_end_utc": ts + pd.Timedelta(minutes=5),
            "open_time_ms": ts.as_unit("ms").astype("int64"),
            "close_time_ms": (ts + pd.Timedelta(minutes=5)).as_unit("ms").astype("int64") - 1,
            "open": vals,
            "high": vals + 2.0,
            "low": vals - 2.0,
            "close": vals + 0.5,
            "volume": np.full(periods, 10.0),
            "quote_volume": vals * 10.0,
            "amount": vals * 10.0,
            "num_trades": np.full(periods, 5, dtype=np.int64),
            "taker_buy_base_vol": np.full(periods, 5.0),
            "taker_buy_quote_vol": vals * 5.0,
            "is_complete": True,
        }
    )


def test_ohlcv_aggregation_exact_rules() -> None:
    df5 = _make_bars(36)  # 3 full hours
    b1h, st = resample_causal_ohlcv(df5, "1h", 12)
    assert st["complete_bars"] == 3 and st["incomplete_buckets_dropped"] == 0
    first_hour = df5.iloc[:12]
    row = b1h.iloc[0]
    assert row["open"] == first_hour["open"].iloc[0]
    assert row["high"] == first_hour["high"].max()
    assert row["low"] == first_hour["low"].min()
    assert row["close"] == first_hour["close"].iloc[-1]
    assert np.isclose(row["volume"], first_hour["volume"].sum())
    assert row["bar_end_utc"] == pd.Timestamp("2025-01-01T01:00:00Z")


def test_incomplete_htf_candle_dropped_and_never_used_at_1035() -> None:
    # 10 days + 10 hours + 35 minutes = 10:35 UTC on day 11
    periods = 10 * 288 + 10 * 12 + 7  # last 5m bar opens 10:30, ends 10:35 UTC
    df5 = _make_bars(periods)
    b1h, st1h = resample_causal_ohlcv(df5, "1h", 12)
    b2h, _ = resample_causal_ohlcv(df5, "2h", 24)
    b1d, _ = resample_causal_ohlcv(df5, "1D", 288)
    assert st1h["incomplete_buckets_dropped"] == 1  # the 10:00–11:00 candle!
    assert b1h["bar_end_utc"].max() == pd.Timestamp("2025-01-11T10:00:00Z")

    # Add 2 more hours so 10:35 has a valid target at 11:35
    df5_full = _make_bars(periods + 24)
    cfg = MTFConfig(lookback_5m=10, lookback_1h=5, lookback_2h=5, lookback_1d=5, stride_minutes=5, forecast_start_utc="2025-01-11T10:35:00Z")
    idx = build_causal_index(df5_full, b1h, b2h, b1d, cfg, "TEST")
    row_1035 = idx[idx["forecast_time_utc"] == pd.Timestamp("2025-01-11T10:35:00Z")].iloc[0]
    assert row_1035["bar_end_1h_utc"] == pd.Timestamp("2025-01-11T10:00:00Z")  # 09:00–10:00 closed candle, NOT 10:00–11:00!
    assert row_1035["bar_end_2h_utc"] == pd.Timestamp("2025-01-11T10:00:00Z")  # 08:00–10:00 closed candle
    assert row_1035["bar_end_1d_utc"] == pd.Timestamp("2025-01-11T00:00:00Z")  # previous UTC day 00:00–24:00
