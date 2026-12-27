"""Target alignment tests verifying r(t) = ln(Close(t+1h) / Close(t))."""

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


def test_target_log_return_exact_alignment() -> None:
    periods = 10 * 288
    ts = pd.date_range("2025-01-01", periods=periods, freq="5min", tz="UTC")
    rng = np.random.default_rng(123)
    close = 3000.0 * np.exp(np.cumsum(rng.normal(0, 0.002, periods)))
    df5 = pd.DataFrame(
        {
            "open_time": ts,
            "bar_end_utc": ts + pd.Timedelta(minutes=5),
            "open_time_ms": ts.as_unit("ms").astype("int64"),
            "close_time_ms": (ts + pd.Timedelta(minutes=5)).as_unit("ms").astype("int64") - 1,
            "open": close,
            "high": close * 1.001,
            "low": close * 0.999,
            "close": close,
            "volume": np.full(periods, 100.0),
            "quote_volume": close * 100.0,
            "amount": close * 100.0,
            "num_trades": np.full(periods, 50, dtype=np.int64),
            "taker_buy_base_vol": np.full(periods, 50.0),
            "taker_buy_quote_vol": close * 50.0,
            "is_complete": True,
        }
    )
    b1h, _ = resample_causal_ohlcv(df5, "1h", 12)
    b2h, _ = resample_causal_ohlcv(df5, "2h", 24)
    b1d, _ = resample_causal_ohlcv(df5, "1D", 288)
    cfg = MTFConfig(lookback_5m=20, lookback_1h=10, lookback_2h=10, lookback_1d=5, forecast_start_utc="2025-01-07T00:00:00Z")
    idx = build_causal_index(df5, b1h, b2h, b1d, cfg, "ETHUSDT")
    assert len(idx) > 0
    for row in idx.itertuples(index=False):
        assert row.target_time_utc == row.forecast_time_utc + pd.Timedelta(hours=1)
        assert row.idx_target_5m == row.idx_5m_end + 12
        expected = np.log(df5.loc[row.idx_target_5m, "close"] / df5.loc[row.idx_5m_end, "close"])
        assert np.isclose(row.target_log_ret, expected, atol=1e-12)
        assert df5.loc[row.idx_5m_end, "bar_end_utc"] == row.forecast_time_utc
        assert df5.loc[row.idx_target_5m, "bar_end_utc"] == row.target_time_utc
