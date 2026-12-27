"""Binance Spot public historical 5-minute OHLCV collector and validator.

Reuses the exact endpoint and validation contract audited in
D:\\Desktop-001\\trading webstie 2.0\\backend\\services\\barFetcher.js
(data-api.binance.vision primary, api.binance.com fallback, no API keys),
extended with:
- Unlimited multi-year pagination
- Retry with exponential backoff & Retry-After handling for 429/418/5xx
- Quote asset volume ('amount') and trade count preservation
- Strict incomplete-candle removal (close_time_ms >= download_time_ms)
- Comprehensive data quality auditing without silently interpolating gaps
- UTC-aligned 1h, 2h, and 1d causal aggregation
"""

from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

PRIMARY_URL = "https://data-api.binance.vision"
FALLBACK_URL = "https://api.binance.com"
ENDPOINT = "/api/v3/klines"
INTERVAL_MS = 5 * 60 * 1000
MAX_LIMIT = 1000

RAW_COLUMNS = [
    "open_time_ms",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "close_time_ms",
    "quote_volume",
    "num_trades",
    "taker_buy_base_vol",
    "taker_buy_quote_vol",
    "ignore",
]


def utc_ms(iso_date: str) -> int:
    dt = datetime.fromisoformat(iso_date.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp() * 1000)


def ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def fetch_page(
    session: requests.Session,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
    limit: int = MAX_LIMIT,
    max_retries: int = 6,
) -> list[list[Any]]:
    params = {
        "symbol": symbol,
        "interval": interval,
        "startTime": str(start_ms),
        "endTime": str(end_ms),
        "limit": str(limit),
    }
    hosts = [PRIMARY_URL, FALLBACK_URL]
    last_err: Exception | None = None
    for attempt in range(max_retries):
        host = hosts[attempt % len(hosts)]
        try:
            resp = session.get(f"{host}{ENDPOINT}", params=params, timeout=15)
            if resp.status_code in (429, 418):
                retry_after = float(resp.headers.get("Retry-After", 2 ** attempt))
                time.sleep(min(max(retry_after, 1.0), 60.0))
                continue
            if resp.status_code >= 500:
                time.sleep(min(1.5 * (2 ** attempt), 30.0))
                continue
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, list):
                raise ValueError(f"Unexpected klines payload type: {type(data)}")
            return data
        except (requests.RequestException, ValueError) as exc:
            last_err = exc
            time.sleep(min(1.0 * (2 ** attempt), 20.0))
    raise RuntimeError(f"Failed fetching {symbol} {interval} [{start_ms}, {end_ms}]: {last_err}")


def collect_symbol(
    symbol: str,
    start_iso: str,
    end_iso: str,
    raw_dir: Path,
    pace_sec: float = 0.08,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    start_ms = utc_ms(start_iso)
    end_ms = utc_ms(end_iso)
    download_start = datetime.now(timezone.utc)
    download_ms = int(download_start.timestamp() * 1000)

    session = requests.Session()
    session.headers.update({"User-Agent": "kronos-mtf-research/1.0"})

    rows: list[list[Any]] = []
    cursor = start_ms
    requests_made = 0
    raw_dup_count = 0
    seen_open_times: set[int] = set()

    print(f"[{symbol}] Collecting 5m klines from {start_iso} to {end_iso} UTC...")
    while cursor <= end_ms:
        batch = fetch_page(session, symbol, "5m", cursor, end_ms, MAX_LIMIT)
        requests_made += 1
        if not batch:
            break
        for r in batch:
            ot = int(r[0])
            if ot in seen_open_times:
                raw_dup_count += 1
            else:
                seen_open_times.add(ot)
            rows.append(r)
        last_open = int(batch[-1][0])
        if requests_made % 50 == 0:
            print(f"  [{symbol}] {requests_made} reqs, {len(rows):,} rows, up to {ms_to_iso(last_open)}")
        if len(batch) < MAX_LIMIT or last_open >= end_ms:
            break
        next_cursor = last_open + INTERVAL_MS
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        time.sleep(pace_sec)

    download_end = datetime.now(timezone.utc)
    raw_df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    raw_df = raw_df.drop(columns=["ignore"])
    int_cols = ["open_time_ms", "close_time_ms", "num_trades"]
    float_cols = ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base_vol", "taker_buy_quote_vol"]
    for c in int_cols:
        raw_df[c] = raw_df[c].astype("int64")
    for c in float_cols:
        raw_df[c] = raw_df[c].astype("float64")

    raw_df["open_time"] = pd.to_datetime(raw_df["open_time_ms"], unit="ms", utc=True)
    raw_df["close_time"] = pd.to_datetime(raw_df["close_time_ms"], unit="ms", utc=True)
    # Preserve raw download separately before any filtering/dedup
    raw_path = raw_dir / f"{symbol}_5m.parquet"
    raw_df.to_parquet(raw_path, index=False)

    meta = {
        "symbol": symbol,
        "interval": "5m",
        "source_primary": PRIMARY_URL,
        "source_fallback": FALLBACK_URL,
        "endpoint": ENDPOINT,
        "requested_start_utc": start_iso,
        "requested_end_utc": end_iso,
        "download_started_utc": download_start.isoformat(),
        "download_finished_utc": download_end.isoformat(),
        "download_cutoff_ms": download_ms,
        "requests_made": requests_made,
        "raw_rows": int(len(raw_df)),
        "raw_duplicate_timestamps": int(raw_dup_count),
        "retrieved_first_open_utc": raw_df["open_time"].min().isoformat() if len(raw_df) else None,
        "retrieved_last_open_utc": raw_df["open_time"].max().isoformat() if len(raw_df) else None,
        "retrieved_last_close_utc": raw_df["close_time"].max().isoformat() if len(raw_df) else None,
        "raw_parquet": str(raw_path),
    }
    print(f"[{symbol}] Done: {len(raw_df):,} raw rows in {requests_made} requests -> {raw_path}")
    return raw_df, meta


def audit_and_clean_5m(raw_df: pd.DataFrame, symbol: str, download_cutoff_ms: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    n_raw = len(raw_df)
    dup_count = int(raw_df.duplicated(subset=["open_time_ms"]).sum())
    df = raw_df.drop_duplicates(subset=["open_time_ms"], keep="first").sort_values("open_time_ms").reset_index(drop=True)

    # Check ordering strictly monotonic after dedup
    is_monotonic = bool(df["open_time_ms"].is_monotonic_increasing and df["open_time_ms"].is_unique)

    # Check incomplete candles (close_time_ms >= download_cutoff_ms)
    incomplete_mask = df["close_time_ms"] >= download_cutoff_ms
    n_incomplete = int(incomplete_mask.sum())

    # Check missing values / infinities
    num_cols = ["open", "high", "low", "close", "volume", "quote_volume"]
    nan_counts = {c: int(df[c].isna().sum()) for c in num_cols}
    inf_counts = {c: int(np.isinf(df[c].to_numpy()).sum()) for c in num_cols}
    has_nonfinite = ~np.isfinite(df[num_cols].to_numpy()).all(axis=1)

    # Price & OHLC validity (strict check from pineInputData.js)
    nonpositive_price = (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
    neg_volume = (df["volume"] < 0) | (df["quote_volume"] < 0)
    ohlc_invalid = (
        (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    zero_volume_mask = df["volume"] == 0

    # Price discontinuities (>10% single 5m jump or timestamp gap)
    diffs_ms = df["open_time_ms"].diff().dropna()
    gap_mask = diffs_ms != INTERVAL_MS
    gap_indices = diffs_ms[gap_mask].index.tolist()
    missing_bars_total = int(((diffs_ms[gap_mask] // INTERVAL_MS) - 1).clip(lower=0).sum())
    gap_details = [
        {
            "prev_open_utc": df.loc[i - 1, "open_time"].isoformat(),
            "next_open_utc": df.loc[i, "open_time"].isoformat(),
            "gap_minutes": int(diffs_ms.loc[i] // 60000),
            "missing_5m_bars": int((diffs_ms.loc[i] // INTERVAL_MS) - 1),
        }
        for i in gap_indices[:30]
    ]

    log_ret = np.log(df["close"] / df["close"].shift(1)).replace([np.inf, -np.inf], np.nan)
    n_large_jumps_5pct = int((log_ret.abs() > 0.05).sum())
    n_large_jumps_10pct = int((log_ret.abs() > 0.10).sum())
    max_abs_log_ret = float(log_ret.abs().max()) if len(log_ret.dropna()) else 0.0

    # Expected grid count between first and last open_time
    expected_bars = int((df["open_time_ms"].iloc[-1] - df["open_time_ms"].iloc[0]) // INTERVAL_MS) + 1

    valid_mask = (~incomplete_mask) & (~has_nonfinite) & (~nonpositive_price) & (~neg_volume) & (~ohlc_invalid)
    clean_df = df.loc[valid_mask].copy().reset_index(drop=True)
    # Kronos expects 'amount' = quote currency turnover (matches quote_volume on Binance)
    clean_df["amount"] = clean_df["quote_volume"]
    # Explicit UTC bar close timestamp (exact boundary: open_time + 5min)
    clean_df["bar_end_utc"] = clean_df["open_time"] + pd.Timedelta(minutes=5)
    clean_df["is_complete"] = True

    quality = {
        "symbol": symbol,
        "interval": "5m",
        "raw_observations": int(n_raw),
        "duplicate_timestamps": dup_count,
        "deduped_observations": int(len(df)),
        "expected_grid_bars": expected_bars,
        "missing_candles": missing_bars_total,
        "missing_gap_events": int(len(gap_indices)),
        "gap_details_sample": gap_details,
        "strictly_monotonic_utc": is_monotonic,
        "first_open_utc": df["open_time"].iloc[0].isoformat(),
        "last_open_utc": df["open_time"].iloc[-1].isoformat(),
        "nan_counts": nan_counts,
        "inf_counts": inf_counts,
        "nonpositive_price_rows": int(nonpositive_price.sum()),
        "negative_volume_rows": int(neg_volume.sum()),
        "invalid_ohlc_rows": int(ohlc_invalid.sum()),
        "zero_volume_rows": int(zero_volume_mask.sum()),
        "incomplete_candles_removed": n_incomplete,
        "large_5m_jumps_gt_5pct": n_large_jumps_5pct,
        "large_5m_jumps_gt_10pct": n_large_jumps_10pct,
        "max_abs_5m_log_return": max_abs_log_ret,
        "complete_valid_observations": int(len(clean_df)),
        "pct_valid_of_deduped": float(100.0 * len(clean_df) / max(len(df), 1)),
        "pct_grid_coverage": float(100.0 * len(clean_df) / max(expected_bars, 1)),
        "gap_handling_policy": "No missing candles interpolated or fabricated. Downstream window builders reject or flag windows spanning missing bars.",
    }
    return clean_df, quality


def resample_causal_ohlcv(df_5m: pd.DataFrame, rule: str, expected_5m_count: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Aggregate UTC-aligned 5m candles to higher timeframe (1h/2h/1d).

    Marks exact bar_count and keeps only COMPLETE bars (all expected 5m candles present)
    unless documented otherwise — preventing partial candles from entering model inputs.
    """
    idx_df = df_5m.set_index("open_time").sort_index()
    agg = idx_df.resample(rule, label="left", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
        quote_volume=("quote_volume", "sum"),
        amount=("amount", "sum"),
        num_trades=("num_trades", "sum"),
        taker_buy_base_vol=("taker_buy_base_vol", "sum"),
        taker_buy_quote_vol=("taker_buy_quote_vol", "sum"),
        n_5m_bars=("close", "count"),
    )
    total_buckets = int(len(agg))
    nonempty = agg[agg["n_5m_bars"] > 0].copy()
    incomplete_buckets = int((nonempty["n_5m_bars"] < expected_5m_count).sum())
    empty_buckets = total_buckets - int(len(nonempty))
    complete = nonempty[nonempty["n_5m_bars"] == expected_5m_count].copy()
    complete = complete.reset_index().rename(columns={"open_time": "open_time"})
    offset = pd.Timedelta(rule)
    complete["bar_end_utc"] = complete["open_time"] + offset
    complete["open_time_ms"] = complete["open_time"].dt.as_unit("ms").astype("int64")
    complete["close_time_ms"] = complete["bar_end_utc"].dt.as_unit("ms").astype("int64") - 1
    complete["is_complete"] = True

    stats = {
        "timeframe": rule,
        "expected_5m_per_bar": expected_5m_count,
        "total_grid_buckets": total_buckets,
        "empty_buckets": empty_buckets,
        "incomplete_buckets_dropped": incomplete_buckets,
        "complete_bars": int(len(complete)),
        "first_open_utc": complete["open_time"].iloc[0].isoformat() if len(complete) else None,
        "last_bar_end_utc": complete["bar_end_utc"].iloc[-1].isoformat() if len(complete) else None,
    }
    return complete, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--start", default="2024-03-01T00:00:00Z")
    parser.add_argument("--end", default="2026-12-20T00:00:00Z")
    parser.add_argument("--data-dir", default=r"D:\kronons ann\research\data")
    parser.add_argument("--pace-sec", type=float, default=0.08)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    meta_dir = data_dir / "metadata"
    for p in (raw_dir, proc_dir, meta_dir):
        p.mkdir(parents=True, exist_ok=True)

    collection_report: dict[str, Any] = {
        "requested_start_utc": args.start,
        "requested_end_utc": args.end,
        "symbols": {},
    }
    quality_report: dict[str, Any] = {"symbols": {}}

    for sym in args.symbols:
        raw_df, col_meta = collect_symbol(sym, args.start, args.end, raw_dir, pace_sec=args.pace_sec)
        collection_report["symbols"][sym] = col_meta

        clean_5m, q5 = audit_and_clean_5m(raw_df, sym, col_meta["download_cutoff_ms"])
        clean_5m.to_parquet(proc_dir / f"{sym}_5m.parquet", index=False)

        tf_stats = {}
        for label, rule, expected in [("1h", "1h", 12), ("2h", "2h", 24), ("1d", "1D", 288)]:
            htf_df, st = resample_causal_ohlcv(clean_5m, rule, expected)
            out_path = proc_dir / f"{sym}_{label}.parquet"
            htf_df.to_parquet(out_path, index=False)
            tf_stats[label] = st
            print(f"  [{sym}] {label}: {st['complete_bars']:,} complete bars (dropped {st['incomplete_buckets_dropped']} incomplete, {st['empty_buckets']} empty)")

        q5["derived_timeframes"] = tf_stats
        quality_report["symbols"][sym] = q5

    with open(meta_dir / "collection_report.json", "w", encoding="utf-8") as f:
        json.dump(collection_report, f, indent=2)
    with open(meta_dir / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)
    print(f"Saved reports to {meta_dir}")


if __name__ == "__main__":
    main()
