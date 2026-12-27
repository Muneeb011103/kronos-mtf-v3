"""V2 expanded causal multi-timeframe dataset & feature engineering pipeline.

Adds 15m, 30m, and 4h timeframes alongside 5m, 1h, 2h, and 1d (all causally
resampled from the exact same complete 5m Binance Spot bars), plus strictly
causal microstructure/order-flow, volatility-normalized returns, RSI/z-scores,
cross-timeframe agreement/correlation, and cross-asset BTC<->ETH lead-lag features.

Preserves all v1 dataset files untouched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SRC_ROOT = Path(r"D:\kronons ann\research\src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.collect_binance import resample_causal_ohlcv  # noqa: E402

DATA_DIR = Path(r"D:\kronons ann\research\data\processed")
META_DIR = Path(r"D:\kronons ann\research\data\metadata")
EXTRA_TFS = [
    ("15m", "15min", 3),
    ("30m", "30min", 6),
    ("4h", "4h", 48),
]


def _rolling_rsi(close: np.ndarray, period: int) -> np.ndarray:
    """Strictly causal Wilder RSI (computed from closed bars <= i)."""
    delta = np.zeros_like(close)
    delta[1:] = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_g = pd.Series(gain).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().to_numpy()
    avg_l = pd.Series(loss).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().to_numpy()
    rs = avg_g / np.maximum(avg_l, 1e-12)
    rsi = 100.0 - 100.0 / (1.0 + rs)
    return np.nan_to_num(rsi, nan=50.0)


def _rolling_pos(close: np.ndarray, high: np.ndarray, low: np.ndarray, win: int) -> np.ndarray:
    s_h = pd.Series(high).rolling(win, min_periods=win).max().to_numpy()
    s_l = pd.Series(low).rolling(win, min_periods=win).min().to_numpy()
    pos = (close - s_l) / np.maximum(s_h - s_l, 1e-12)
    return np.nan_to_num(pos, nan=0.5)


def _rolling_z(close: np.ndarray, win: int) -> np.ndarray:
    s = pd.Series(close)
    m = s.rolling(win, min_periods=win).mean().to_numpy()
    sd = s.rolling(win, min_periods=win).std(ddof=0).to_numpy()
    return np.nan_to_num((close - m) / np.maximum(sd, 1e-12), nan=0.0)


def _rolling_tbr(tb: np.ndarray, v: np.ndarray, win: int) -> np.ndarray:
    stb = pd.Series(tb).rolling(win, min_periods=win).sum().to_numpy()
    sv = pd.Series(v).rolling(win, min_periods=win).sum().to_numpy()
    return np.nan_to_num(stb / np.maximum(sv, 1e-12), nan=0.5)


def _rolling_vwap_dist(close: np.ndarray, q: np.ndarray, v: np.ndarray, win: int) -> np.ndarray:
    sq = pd.Series(q).rolling(win, min_periods=win).sum().to_numpy()
    sv = pd.Series(v).rolling(win, min_periods=win).sum().to_numpy()
    vwap = sq / np.maximum(sv, 1e-12)
    return np.nan_to_num(np.log(np.maximum(close, 1e-12) / np.maximum(vwap, 1e-12)), nan=0.0)


def _safe_log_ret(c: np.ndarray, lag: int) -> np.ndarray:
    out = np.zeros_like(c)
    out[lag:] = np.log(np.maximum(c[lag:], 1e-12) / np.maximum(c[:-lag], 1e-12))
    return out


def compute_5m_causal_panel(bars: pd.DataFrame) -> pd.DataFrame:
    """Vectorized, strictly causal per-bar feature panel computed on 5m bars (bar i uses ONLY bars <= i)."""
    o = bars["open"].to_numpy(np.float64)
    h = bars["high"].to_numpy(np.float64)
    l = bars["low"].to_numpy(np.float64)
    c = bars["close"].to_numpy(np.float64)
    v = bars["volume"].to_numpy(np.float64)
    q = bars["quote_volume"].to_numpy(np.float64)
    tb = bars["taker_buy_base_vol"].to_numpy(np.float64)
    nt = bars["num_trades"].to_numpy(np.float64)

    r1 = _safe_log_ret(c, 1)
    r_s = pd.Series(r1)
    v_s = pd.Series(v)
    hl_s = pd.Series(np.log(np.maximum(h, 1e-12) / np.maximum(l, 1e-12)) ** 2)

    # Realized volatilities (exact bar counts: 1h=12, 4h=48, 24h=288, 7d=2016)
    rv_1h = np.maximum(r_s.rolling(12, min_periods=12).std(ddof=0).to_numpy(), 1e-6)
    rv_4h = np.maximum(r_s.rolling(48, min_periods=48).std(ddof=0).to_numpy(), 1e-6)
    rv_24h = np.maximum(r_s.rolling(288, min_periods=288).std(ddof=0).to_numpy(), 1e-6)
    rv_7d = np.maximum(r_s.rolling(2016, min_periods=288).std(ddof=0).to_numpy(), 1e-6)
    park_4h = np.sqrt(hl_s.rolling(48, min_periods=48).mean().to_numpy() / (4.0 * np.log(2.0)))

    # Log returns across all horizons
    r_5m = r1
    r_15m = _safe_log_ret(c, 3)
    r_30m = _safe_log_ret(c, 6)
    r_1h = _safe_log_ret(c, 12)
    r_2h = _safe_log_ret(c, 24)
    r_4h = _safe_log_ret(c, 48)
    r_8h = _safe_log_ret(c, 96)
    r_12h = _safe_log_ret(c, 144)
    r_24h = _safe_log_ret(c, 288)
    r_3d = _safe_log_ret(c, 864)
    r_7d = _safe_log_ret(c, 2016)

    # Volatility-normalized returns (makes BTC & ETH and calm vs crash directly comparable!)
    rn_5m = np.clip(r_5m / rv_4h, -8.0, 8.0)
    rn_15m = np.clip(r_15m / (rv_4h * np.sqrt(3)), -8.0, 8.0)
    rn_30m = np.clip(r_30m / (rv_4h * np.sqrt(6)), -8.0, 8.0)
    rn_1h = np.clip(r_1h / (rv_24h * np.sqrt(12)), -8.0, 8.0)
    rn_2h = np.clip(r_2h / (rv_24h * np.sqrt(24)), -8.0, 8.0)
    rn_4h = np.clip(r_4h / (rv_24h * np.sqrt(48)), -8.0, 8.0)
    rn_8h = np.clip(r_8h / (rv_7d * np.sqrt(96)), -8.0, 8.0)
    rn_12h = np.clip(r_12h / (rv_7d * np.sqrt(144)), -8.0, 8.0)
    rn_24h = np.clip(r_24h / (rv_7d * np.sqrt(288)), -8.0, 8.0)
    rn_3d = np.clip(r_3d / (rv_7d * np.sqrt(864)), -8.0, 8.0)
    rn_7d = np.clip(r_7d / (rv_7d * np.sqrt(2016)), -8.0, 8.0)

    # Range positions & z-scores
    pos_1h = _rolling_pos(c, h, l, 12)
    pos_2h = _rolling_pos(c, h, l, 24)
    pos_4h = _rolling_pos(c, h, l, 48)
    pos_12h = _rolling_pos(c, h, l, 144)
    pos_24h = _rolling_pos(c, h, l, 288)
    pos_3d = _rolling_pos(c, h, l, 864)
    pos_7d = _rolling_pos(c, h, l, 2016)

    z_1h = np.clip(_rolling_z(c, 12), -5.0, 5.0)
    z_2h = np.clip(_rolling_z(c, 24), -5.0, 5.0)
    z_4h = np.clip(_rolling_z(c, 48), -5.0, 5.0)
    z_12h = np.clip(_rolling_z(c, 144), -5.0, 5.0)
    z_24h = np.clip(_rolling_z(c, 288), -5.0, 5.0)
    z_7d = np.clip(_rolling_z(c, 2016), -5.0, 5.0)

    # Multi-TF RSI proxies (computed at 5m resolution for smooth causal updates)
    rsi_1h_eq = (_rolling_rsi(c, 12 * 14) - 50.0) / 50.0
    rsi_15m_eq = (_rolling_rsi(c, 3 * 14) - 50.0) / 50.0
    rsi_5m = (_rolling_rsi(c, 14) - 50.0) / 50.0

    # Order flow / aggressive buyer imbalance (invisible to Kronos!)
    tbr_5m = np.nan_to_num(tb / np.maximum(v, 1e-12), nan=0.5) - 0.5
    tbr_15m = _rolling_tbr(tb, v, 3) - 0.5
    tbr_30m = _rolling_tbr(tb, v, 6) - 0.5
    tbr_1h = _rolling_tbr(tb, v, 12) - 0.5
    tbr_4h = _rolling_tbr(tb, v, 48) - 0.5
    tbr_24h = _rolling_tbr(tb, v, 288) - 0.5

    # Order-flow exhaustion / divergence & trade size intensity
    tbr_delta_1_4 = tbr_1h - tbr_4h
    tbr_delta_4_24 = tbr_4h - tbr_24h
    of_div_1h = tbr_1h - 0.05 * np.tanh(rn_1h)
    of_div_4h = tbr_4h - 0.05 * np.tanh(rn_4h)

    v_1h = v_s.rolling(12, min_periods=12).mean().to_numpy()
    v_4h = v_s.rolling(48, min_periods=48).mean().to_numpy()
    v_24h = v_s.rolling(288, min_periods=288).mean().to_numpy()
    v_24h_sd = np.maximum(v_s.rolling(288, min_periods=288).std(ddof=0).to_numpy(), 1e-9)
    vol_z_1h = np.clip((v_1h - v_24h) / v_24h_sd, -5.0, 5.0)
    vol_ratio_1_4 = np.log(np.maximum(v_1h, 1e-9) / np.maximum(v_4h, 1e-9))
    vol_ratio_4_24 = np.log(np.maximum(v_4h, 1e-9) / np.maximum(v_24h, 1e-9))

    q_1h = pd.Series(q).rolling(12, min_periods=12).sum().to_numpy()
    nt_1h = np.maximum(pd.Series(nt).rolling(12, min_periods=12).sum().to_numpy(), 1.0)
    q_24h = pd.Series(q).rolling(288, min_periods=288).sum().to_numpy()
    nt_24h = np.maximum(pd.Series(nt).rolling(288, min_periods=288).sum().to_numpy(), 1.0)
    avg_trade_sz_ratio = np.clip(np.log(np.maximum(q_1h / nt_1h, 1e-9) / np.maximum(q_24h / nt_24h, 1e-9)), -4.0, 4.0)
    trade_rate_ratio = np.clip(np.log((nt_1h / 12.0) / np.maximum(nt_24h / 288.0, 1e-9)), -4.0, 4.0)

    # VWAP distances (normalized by volatility!)
    vwap_d_1h = np.clip(_rolling_vwap_dist(c, q, v, 12) / (rv_24h * np.sqrt(12)), -6.0, 6.0)
    vwap_d_4h = np.clip(_rolling_vwap_dist(c, q, v, 48) / (rv_24h * np.sqrt(48)), -6.0, 6.0)
    vwap_d_24h = np.clip(_rolling_vwap_dist(c, q, v, 288) / (rv_7d * np.sqrt(288)), -6.0, 6.0)

    # Candle body/wick imbalance (aggregated over 1h & 4h)
    rng = np.maximum(h - l, 1e-12)
    body_5m = (c - o) / rng
    upper_wick_5m = (h - np.maximum(o, c)) / rng
    lower_wick_5m = (np.minimum(o, c) - l) / rng
    body_1h = pd.Series(body_5m).rolling(12, min_periods=12).mean().to_numpy()
    wick_imb_1h = pd.Series(upper_wick_5m - lower_wick_5m).rolling(12, min_periods=12).mean().to_numpy()
    wick_imb_4h = pd.Series(upper_wick_5m - lower_wick_5m).rolling(48, min_periods=48).mean().to_numpy()

    # Volatility regime ratios & autocorrelation / leverage correlation
    rv_ratio_1_4 = np.log(rv_1h / rv_4h)
    rv_ratio_4_24 = np.log(rv_4h / rv_24h)
    rv_ratio_24_7d = np.log(rv_24h / rv_7d)
    park_vs_rv_4h = np.log(np.maximum(park_4h, 1e-6) / rv_4h)

    r_lag1 = r_s.shift(1)
    r_lag12 = pd.Series(r_1h).shift(12)
    ac_5m_4h = np.nan_to_num(r_s.rolling(48, min_periods=48).corr(r_lag1).to_numpy(), nan=0.0)
    ac_5m_24h = np.nan_to_num(r_s.rolling(288, min_periods=288).corr(r_lag1).to_numpy(), nan=0.0)
    ac_1h_24h = np.nan_to_num(pd.Series(r_1h).rolling(288, min_periods=288).corr(r_lag12).to_numpy(), nan=0.0)
    vr_corr_4h = np.nan_to_num(r_s.rolling(48, min_periods=48).corr(v_s).to_numpy(), nan=0.0)
    vr_corr_24h = np.nan_to_num(r_s.rolling(288, min_periods=288).corr(v_s).to_numpy(), nan=0.0)
    tbr_ret_corr_4h = np.nan_to_num(r_s.rolling(48, min_periods=48).corr(pd.Series(tbr_5m)).to_numpy(), nan=0.0)

    # Cross-timeframe agreement & momentum acceleration/reversal spreads
    signs = [np.sign(x) for x in (r_15m, r_30m, r_1h, r_2h, r_4h, r_12h, r_24h)]
    tf_agree_all = np.mean(signs, axis=0)
    tf_agree_short = np.mean([np.sign(r_15m), np.sign(r_30m), np.sign(r_1h), np.sign(r_2h), np.sign(r_4h)], axis=0)
    tf_pos_mean_4h_24h = 0.5 * (pos_4h + pos_24h)
    tf_pos_spread_1h_24h = pos_1h - pos_24h
    tf_pos_spread_4h_7d = pos_4h - pos_7d
    mom_spread_1h_4h = rn_1h - rn_4h
    mom_spread_4h_24h = rn_4h - rn_24h
    mom_spread_1h_24h = rn_1h - rn_24h
    # Exhaustion interaction: extreme 4h position * heavy buying/selling
    exhaust_pos_tbr_4h = (pos_4h - 0.5) * tbr_4h
    exhaust_pos_vol_4h = (pos_4h - 0.5) * np.clip(vol_ratio_4_24, -2.0, 2.0)

    # Up-bar fraction inside recent windows (breadth / consistency of move)
    up_f = (r1 > 0).astype(np.float64)
    up_frac_1h = pd.Series(up_f).rolling(12, min_periods=12).mean().to_numpy() - 0.5
    up_frac_4h = pd.Series(up_f).rolling(48, min_periods=48).mean().to_numpy() - 0.5
    up_frac_24h = pd.Series(up_f).rolling(288, min_periods=288).mean().to_numpy() - 0.5

    # Max 5m shock inside last 1h & 4h (liquidation/spike detection!)
    max_abs_5m_1h = pd.Series(np.abs(rn_5m)).rolling(12, min_periods=12).max().to_numpy()
    max_abs_5m_4h = pd.Series(np.abs(rn_5m)).rolling(48, min_periods=48).max().to_numpy()
    signed_shock_1h = pd.Series(r1).rolling(12, min_periods=12).apply(lambda x: x[np.argmax(np.abs(x))], raw=True).to_numpy() / np.maximum(rv_24h, 1e-6)
    signed_shock_1h = np.clip(np.nan_to_num(signed_shock_1h, nan=0.0), -10.0, 10.0)

    data = {
        "r_5m": r_5m, "r_15m": r_15m, "r_30m": r_30m, "r_1h": r_1h, "r_2h": r_2h, "r_4h": r_4h,
        "r_12h": r_12h, "r_24h": r_24h, "r_7d": r_7d,
        "rn_5m": rn_5m, "rn_15m": rn_15m, "rn_30m": rn_30m, "rn_1h": rn_1h, "rn_2h": rn_2h,
        "rn_4h": rn_4h, "rn_8h": rn_8h, "rn_12h": rn_12h, "rn_24h": rn_24h, "rn_3d": rn_3d, "rn_7d": rn_7d,
        "pos_1h": pos_1h - 0.5, "pos_2h": pos_2h - 0.5, "pos_4h": pos_4h - 0.5,
        "pos_12h": pos_12h - 0.5, "pos_24h": pos_24h - 0.5, "pos_3d": pos_3d - 0.5, "pos_7d": pos_7d - 0.5,
        "z_1h": z_1h, "z_2h": z_2h, "z_4h": z_4h, "z_12h": z_12h, "z_24h": z_24h, "z_7d": z_7d,
        "rsi_5m": rsi_5m, "rsi_15m_eq": rsi_15m_eq, "rsi_1h_eq": rsi_1h_eq,
        "tbr_5m": tbr_5m, "tbr_15m": tbr_15m, "tbr_30m": tbr_30m, "tbr_1h": tbr_1h, "tbr_4h": tbr_4h, "tbr_24h": tbr_24h,
        "tbr_delta_1_4": tbr_delta_1_4, "tbr_delta_4_24": tbr_delta_4_24, "of_div_1h": of_div_1h, "of_div_4h": of_div_4h,
        "vol_z_1h": vol_z_1h, "vol_ratio_1_4": vol_ratio_1_4, "vol_ratio_4_24": vol_ratio_4_24,
        "avg_trade_sz_ratio": avg_trade_sz_ratio, "trade_rate_ratio": trade_rate_ratio,
        "vwap_d_1h": vwap_d_1h, "vwap_d_4h": vwap_d_4h, "vwap_d_24h": vwap_d_24h,
        "body_5m": body_5m, "body_1h": body_1h, "wick_imb_1h": wick_imb_1h, "wick_imb_4h": wick_imb_4h,
        "rv_1h": rv_1h, "rv_4h": rv_4h, "rv_24h": rv_24h, "rv_7d": rv_7d,
        "rv_ratio_1_4": rv_ratio_1_4, "rv_ratio_4_24": rv_ratio_4_24, "rv_ratio_24_7d": rv_ratio_24_7d,
        "park_vs_rv_4h": park_vs_rv_4h,
        "ac_5m_4h": ac_5m_4h, "ac_5m_24h": ac_5m_24h, "ac_1h_24h": ac_1h_24h,
        "vr_corr_4h": vr_corr_4h, "vr_corr_24h": vr_corr_24h, "tbr_ret_corr_4h": tbr_ret_corr_4h,
        "tf_agree_all": tf_agree_all, "tf_agree_short": tf_agree_short,
        "tf_pos_mean_4h_24h": tf_pos_mean_4h_24h - 0.5,
        "tf_pos_spread_1h_24h": tf_pos_spread_1h_24h, "tf_pos_spread_4h_7d": tf_pos_spread_4h_7d,
        "mom_spread_1h_4h": mom_spread_1h_4h, "mom_spread_4h_24h": mom_spread_4h_24h, "mom_spread_1h_24h": mom_spread_1h_24h,
        "exhaust_pos_tbr_4h": exhaust_pos_tbr_4h, "exhaust_pos_vol_4h": exhaust_pos_vol_4h,
        "up_frac_1h": up_frac_1h, "up_frac_4h": up_frac_4h, "up_frac_24h": up_frac_24h,
        "max_abs_5m_1h": max_abs_5m_1h, "max_abs_5m_4h": max_abs_5m_4h, "signed_shock_1h": signed_shock_1h,
    }
    return pd.DataFrame(data)


def main() -> None:
    # 1. Resample causal 15m, 30m, 4h bars for both symbols
    extra_meta = {}
    bars_5m_map = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        b5 = pd.read_parquet(DATA_DIR / f"{sym}_5m.parquet")
        bars_5m_map[sym] = b5
        extra_meta[sym] = {}
        for label, rule, exp_n in EXTRA_TFS:
            df_tf, rep = resample_causal_ohlcv(b5, rule, exp_n)
            out_p = DATA_DIR / f"{sym}_{label}.parquet"
            df_tf.to_parquet(out_p, index=False)
            extra_meta[sym][label] = rep
            print(f"[{sym} {label}] complete_bars={rep['complete_bars']:,} dropped_incomplete={rep['incomplete_buckets_dropped']} -> {out_p.name}")

    # 2. Compute vectorized 5m causal panels for BTC & ETH
    print("\nComputing vectorized causal feature panels (5m resolution)...")
    panel_btc = compute_5m_causal_panel(bars_5m_map["BTCUSDT"])
    panel_eth = compute_5m_causal_panel(bars_5m_map["ETHUSDT"])

    # Compute rolling BTC-ETH cross-asset correlation strictly causally on 5m returns
    r_btc = pd.Series(panel_btc["r_5m"].to_numpy())
    r_eth = pd.Series(panel_eth["r_5m"].to_numpy())
    xa_corr_4h = np.nan_to_num(r_btc.rolling(48, min_periods=48).corr(r_eth).to_numpy(), nan=0.0)
    xa_corr_24h = np.nan_to_num(r_btc.rolling(288, min_periods=288).corr(r_eth).to_numpy(), nan=0.0)

    # 3. Align exact hourly indices (same exact forecast_time_utc & splits as v1!)
    panels = {"BTCUSDT": (panel_btc, panel_eth), "ETHUSDT": (panel_eth, panel_btc)}
    for sym in ("BTCUSDT", "ETHUSDT"):
        idx_df = pd.read_parquet(DATA_DIR / f"{sym}_mtf_index.parquet")
        base_cols = [
            "symbol", "forecast_time_utc", "target_time_utc",
            "bar_end_1h_utc", "bar_end_2h_utc", "bar_end_1d_utc",
            "idx_5m_end", "idx_1h_end", "idx_2h_end", "idx_1d_end", "idx_target_5m",
            "close_t", "close_t_plus_1h", "target_log_ret", "split",
        ]
        out = idx_df[base_cols].copy()

        # Causal searchsorted for 15m, 30m, 4h (bar_end_utc <= forecast_time_utc)
        t_ns = out["forecast_time_utc"].dt.as_unit("ns").astype("int64").to_numpy()
        for label, _, _ in EXTRA_TFS:
            df_tf = pd.read_parquet(DATA_DIR / f"{sym}_{label}.parquet")
            end_ns = df_tf["bar_end_utc"].dt.as_unit("ns").astype("int64").to_numpy()
            pos = np.searchsorted(end_ns, t_ns, side="right") - 1
            assert np.all(pos >= 128), f"{sym} {label} insufficient warmup: min pos={pos.min()}"
            assert np.all(end_ns[pos] <= t_ns), f"Leakage detected in {sym} {label}!"
            out[f"idx_{label}_end"] = pos.astype(np.int64)
            out[f"bar_end_{label}_utc"] = pd.to_datetime(end_ns[pos], unit="ns", utc=True)

        # Also save 5m-lagged target (for ZERO bid-ask bounce verification!) & 4h forward return (for multi-horizon analysis!)
        c5 = bars_5m_map[sym]["close"].to_numpy(np.float64)
        ei = out["idx_5m_end"].to_numpy()
        ti = out["idx_target_5m"].to_numpy()
        has_lag = (ti + 1) < len(c5)
        y_lag5m = np.full(len(out), np.nan)
        y_lag5m[has_lag] = np.log(c5[ti[has_lag] + 1] / c5[ei[has_lag] + 1])
        out["target_log_ret_lag5m"] = y_lag5m

        has_4h = (ei + 48) < len(c5)
        y_4h = np.full(len(out), np.nan)
        y_4h[has_4h] = np.log(c5[ei[has_4h] + 48] / c5[ei[has_4h]])
        out["target_log_ret_4h"] = y_4h

        # Slice own & cross-asset causal features strictly at idx_5m_end
        own_p, oth_p = panels[sym]
        own_s = own_p.iloc[ei].reset_index(drop=True)
        oth_s = oth_p.iloc[ei].reset_index(drop=True)

        # Drop raw unscaled 1h..7d returns? Keep rn_* and key raw features
        own_cols = [c for c in own_s.columns if not c.startswith("r_") or c in ("r_1h", "r_4h")]
        feat_df = own_s[own_cols].copy()

        # Cross-asset lead-lag & spread features (strictly causal at <= t)
        for col in ("rn_5m", "rn_15m", "rn_30m", "rn_1h", "rn_2h", "rn_4h", "rn_24h", "pos_4h", "pos_24h", "z_4h", "tbr_1h", "tbr_4h", "rv_ratio_1_4", "tf_agree_short"):
            feat_df[f"oth_{col}"] = oth_s[col].to_numpy()
        feat_df["xa_spread_1h"] = feat_df["rn_1h"] - feat_df["oth_rn_1h"]
        feat_df["xa_spread_4h"] = feat_df["rn_4h"] - feat_df["oth_rn_4h"]
        feat_df["xa_spread_24h"] = feat_df["rn_24h"] - feat_df["oth_rn_24h"]
        feat_df["xa_pos4h_diff"] = feat_df["pos_4h"] - feat_df["oth_pos_4h"]
        feat_df["xa_tbr1h_diff"] = feat_df["tbr_1h"] - feat_df["oth_tbr_1h"]
        feat_df["xa_corr_4h"] = xa_corr_4h[ei]
        feat_df["xa_corr_24h"] = xa_corr_24h[ei]

        # Cyclical UTC time features
        ts = out["forecast_time_utc"]
        feat_df["hour_sin"] = np.sin(2 * np.pi * ts.dt.hour / 24.0)
        feat_df["hour_cos"] = np.cos(2 * np.pi * ts.dt.hour / 24.0)
        feat_df["dow_sin"] = np.sin(2 * np.pi * ts.dt.dayofweek / 7.0)
        feat_df["dow_cos"] = np.cos(2 * np.pi * ts.dt.dayofweek / 7.0)
        feat_df["is_us_session"] = ((ts.dt.hour >= 13) & (ts.dt.hour <= 20)).astype(np.float64)
        feat_df["is_asia_session"] = ((ts.dt.hour >= 0) & (ts.dt.hour <= 7)).astype(np.float64)

        full = pd.concat([out.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)
        assert full[feat_df.columns].isna().sum().sum() == 0, "NaNs found in v2 features!"
        assert np.isfinite(full[feat_df.columns].to_numpy()).all(), "Infs found in v2 features!"

        out_p = DATA_DIR / f"{sym}_mtf_v2_index.parquet"
        full.to_parquet(out_p, index=False)
        extra_meta[sym]["v2_feature_cols"] = list(feat_df.columns)
        extra_meta[sym]["n_v2_features"] = len(feat_df.columns)
        print(f"[{sym}] Saved {out_p.name}: {len(full):,} rows x {len(feat_df.columns)} causal features (0 NaNs, 0 Infs)")

    with open(META_DIR / "v2_dataset_meta.json", "w", encoding="utf-8") as f:
        json.dump(extra_meta, f, indent=2)
    print(f"Saved {META_DIR / 'v2_dataset_meta.json'}")


if __name__ == "__main__":
    main()