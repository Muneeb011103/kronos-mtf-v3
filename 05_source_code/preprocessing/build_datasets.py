"""Leakage-free multi-timeframe dataset alignment, splitting, and feature builders.

Guarantees:
1. Forecast timestamp `t` is the exact UTC close time of the last 5m input bar.
2. Higher-timeframe bars (`1h`, `2h`, `1d`) enter an input window ONLY if
   `bar_end_utc <= t` (completely closed before prediction time).
3. Target is `r(t) = ln(Close(t + 1h) / Close(t))`, strictly 12 x 5m bars ahead.
4. Any window with missing 5m bars or missing target bar is skipped (no silent interpolation).
5. Chronological 70% / 15% / 15% split with explicit purge so NO training target
   overlaps validation and NO validation target overlaps test.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

FEATURE_COLS = ["open", "high", "low", "close", "volume", "amount"]


@dataclass(frozen=True)
class MTFConfig:
    lookback_5m: int = 256
    lookback_1h: int = 128
    lookback_2h: int = 96
    lookback_1d: int = 90
    horizon_minutes: int = 60
    stride_minutes: int = 60
    forecast_start_utc: str = "2024-07-01T00:00:00Z"  # Strictly after Kronos June 2024 cutoff!
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15


def build_causal_index(
    bars_5m: pd.DataFrame,
    bars_1h: pd.DataFrame,
    bars_2h: pd.DataFrame,
    bars_1d: pd.DataFrame,
    cfg: MTFConfig,
    symbol: str,
) -> pd.DataFrame:
    """Build table of valid causally aligned forecast timestamps and exact bar end indices.

    For each forecast timestamp `t` (UTC), stores:
      - `idx_5m_end`: inclusive row index in `bars_5m` of the bar with `bar_end_utc == t`
      - `idx_1h_end`: inclusive row index in `bars_1h` of the latest bar with `bar_end_utc <= t`
      - `idx_2h_end`: inclusive row index in `bars_2h` of the latest bar with `bar_end_utc <= t`
      - `idx_1d_end`: inclusive row index in `bars_1d` of the latest bar with `bar_end_utc <= t`
      - `idx_target_5m`: row index in `bars_5m` of the bar with `bar_end_utc == t + horizon`
      - `close_t`, `close_t_plus_1h`, `target_log_ret`
    """
    for df in (bars_5m, bars_1h, bars_2h, bars_1d):
        assert df["bar_end_utc"].is_monotonic_increasing and df["bar_end_utc"].is_unique, "Bars must be sorted & unique"

    end_5m_ns = bars_5m["bar_end_utc"].dt.as_unit("ns").astype("int64").to_numpy()
    end_1h_ns = bars_1h["bar_end_utc"].dt.as_unit("ns").astype("int64").to_numpy()
    end_2h_ns = bars_2h["bar_end_utc"].dt.as_unit("ns").astype("int64").to_numpy()
    end_1d_ns = bars_1d["bar_end_utc"].dt.as_unit("ns").astype("int64").to_numpy()
    close_5m = bars_5m["close"].to_numpy(dtype=np.float64)

    ns_5m = 5 * 60 * 1_000_000_000
    horizon_ns = cfg.horizon_minutes * 60 * 1_000_000_000
    stride_ns = cfg.stride_minutes * 60 * 1_000_000_000
    start_ns = int(pd.Timestamp(cfg.forecast_start_utc).as_unit("ns").value)

    end_5m_map = {int(ts): i for i, ts in enumerate(end_5m_ns)}

    # Check if every 5m bar timestamp matches stride grid & >= forecast_start_utc
    t_candidates = end_5m_ns[(end_5m_ns >= start_ns) & ((end_5m_ns % stride_ns) == 0)]

    # Vectorized searchsorted for highest bar_end_utc <= t
    idx_1h = np.searchsorted(end_1h_ns, t_candidates, side="right") - 1
    idx_2h = np.searchsorted(end_2h_ns, t_candidates, side="right") - 1
    idx_1d = np.searchsorted(end_1d_ns, t_candidates, side="right") - 1

    # Also build prefix gap indicators on 5m to reject windows spanning missing bars
    is_contiguous_5m = np.zeros(len(end_5m_ns), dtype=np.int32)
    is_contiguous_5m[1:] = (np.diff(end_5m_ns) == ns_5m).astype(np.int32)
    gap_prefix = np.concatenate([[0], np.cumsum(1 - is_contiguous_5m)])  # number of gaps up to i

    # Precompute contiguous flags on HTFs (optional strict check: verify no missing bars in HTF lookback)
    rows = []
    skipped_missing_target = 0
    skipped_warmup = 0
    skipped_gap_5m = 0

    for t_ns, i1h, i2h, i1d in zip(t_candidates, idx_1h, idx_2h, idx_1d):
        t_int = int(t_ns)
        i5 = end_5m_map[t_int]
        i5_target = end_5m_map.get(t_int + horizon_ns, -1)
        if i5_target < 0:
            skipped_missing_target += 1
            continue
        if (
            i5 < cfg.lookback_5m - 1
            or i1h < cfg.lookback_1h - 1
            or i2h < cfg.lookback_2h - 1
            or i1d < cfg.lookback_1d - 1
        ):
            skipped_warmup += 1
            continue
        # Reject if any gap exists inside [i5 - lookback_5m + 1, i5]
        start_5m = i5 - cfg.lookback_5m + 1
        if (gap_prefix[i5 + 1] - gap_prefix[start_5m + 1]) > 0:
            skipped_gap_5m += 1
            continue

        c0 = close_5m[i5]
        c1 = close_5m[i5_target]
        rows.append(
            {
                "symbol": symbol,
                "forecast_time_utc": pd.Timestamp(t_int, tz="UTC"),
                "target_time_utc": pd.Timestamp(t_int + horizon_ns, tz="UTC"),
                "bar_end_1h_utc": pd.Timestamp(int(end_1h_ns[i1h]), tz="UTC"),
                "bar_end_2h_utc": pd.Timestamp(int(end_2h_ns[i2h]), tz="UTC"),
                "bar_end_1d_utc": pd.Timestamp(int(end_1d_ns[i1d]), tz="UTC"),
                "idx_5m_end": int(i5),
                "idx_1h_end": int(i1h),
                "idx_2h_end": int(i2h),
                "idx_1d_end": int(i1d),
                "idx_target_5m": int(i5_target),
                "close_t": float(c0),
                "close_t_plus_1h": float(c1),
                "target_log_ret": float(np.log(c1 / c0)),
            }
        )

    out = pd.DataFrame(rows)
    out.attrs["skipped"] = {
        "missing_target": skipped_missing_target,
        "warmup": skipped_warmup,
        "gap_5m": skipped_gap_5m,
    }
    return out


def assign_purged_chronological_splits(
    index_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Assign chronological train/val/test splits with strict target-overlap purge."""
    df = index_df.sort_values("forecast_time_utc").reset_index(drop=True)
    n = len(df)
    train_cut = int(n * train_ratio)
    val_cut = int(n * (train_ratio + val_ratio))

    val_start_t = df.loc[train_cut, "forecast_time_utc"]
    test_start_t = df.loc[val_cut, "forecast_time_utc"]

    split = np.full(n, "purged", dtype=object)
    # Train: forecast_time < val_start_t AND target_time <= val_start_t (zero overlap with val!)
    train_mask = (df["forecast_time_utc"] < val_start_t) & (df["target_time_utc"] <= val_start_t)
    # Val: val_start_t <= forecast_time < test_start_t AND target_time <= test_start_t
    val_mask = (
        (df["forecast_time_utc"] >= val_start_t)
        & (df["forecast_time_utc"] < test_start_t)
        & (df["target_time_utc"] <= test_start_t)
    )
    test_mask = df["forecast_time_utc"] >= test_start_t

    split[train_mask.to_numpy()] = "train"
    split[val_mask.to_numpy()] = "val"
    split[test_mask.to_numpy()] = "test"
    df["split"] = split

    meta = {
        "total_aligned_rows": int(n),
        "val_start_boundary_utc": val_start_t.isoformat(),
        "test_start_boundary_utc": test_start_t.isoformat(),
        "counts": {s: int((df["split"] == s).sum()) for s in ["train", "val", "test", "purged"]},
        "ranges": {
            s: {
                "first_forecast_utc": df.loc[df["split"] == s, "forecast_time_utc"].min().isoformat(),
                "last_forecast_utc": df.loc[df["split"] == s, "forecast_time_utc"].max().isoformat(),
                "last_target_utc": df.loc[df["split"] == s, "target_time_utc"].max().isoformat(),
            }
            for s in ["train", "val", "test"]
            if (df["split"] == s).any()
        },
    }
    return df, meta


def compute_causal_tabular_features(
    bars_5m: pd.DataFrame,
    bars_1h: pd.DataFrame,
    bars_2h: pd.DataFrame,
    bars_1d: pd.DataFrame,
    index_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly causal engineered features for E0b Ridge Regression & regime analysis."""
    c5 = bars_5m["close"].to_numpy(dtype=np.float64)
    v5 = bars_5m["volume"].to_numpy(dtype=np.float64)
    h5 = bars_5m["high"].to_numpy(dtype=np.float64)
    l5 = bars_5m["low"].to_numpy(dtype=np.float64)

    c1h = bars_1h["close"].to_numpy(dtype=np.float64)
    c2h = bars_2h["close"].to_numpy(dtype=np.float64)
    c1d = bars_1d["close"].to_numpy(dtype=np.float64)

    r5 = np.zeros_like(c5)
    r5[1:] = np.log(c5[1:] / np.maximum(c5[:-1], 1e-12))

    # Cumulative prefix sums for fast O(1) realized vol & volume stats
    feats = []
    for row in index_df.itertuples(index=False):
        i5, i1h, i2h, i1d = row.idx_5m_end, row.idx_1h_end, row.idx_2h_end, row.idx_1d_end
        ret_5m_1 = np.log(c5[i5] / c5[i5 - 1])
        ret_5m_3 = np.log(c5[i5] / c5[i5 - 3])
        ret_5m_6 = np.log(c5[i5] / c5[i5 - 6])
        ret_5m_12 = np.log(c5[i5] / c5[i5 - 12])
        ret_5m_36 = np.log(c5[i5] / c5[i5 - 36])
        ret_5m_144 = np.log(c5[i5] / c5[i5 - 144])

        rv_1h = float(np.std(r5[i5 - 11 : i5 + 1]))
        rv_6h = float(np.std(r5[i5 - 71 : i5 + 1]))
        rv_24h = float(np.std(r5[i5 - 255 : i5 + 1]))  # legacy name: 256 x 5m = 21h20m lookback window (kept for v1 reproducibility)
        hl_range_12 = float((h5[i5 - 11 : i5 + 1].max() - l5[i5 - 11 : i5 + 1].min()) / c5[i5])
        vol_z = float((v5[i5 - 11 : i5 + 1].mean() - v5[i5 - 255 : i5 + 1].mean()) / (v5[i5 - 255 : i5 + 1].std() + 1e-9))

        ret_1h_1 = np.log(c1h[i1h] / c1h[i1h - 1])
        ret_1h_4 = np.log(c1h[i1h] / c1h[i1h - 4])
        ret_1h_24 = np.log(c1h[i1h] / c1h[i1h - 24])
        ret_2h_1 = np.log(c2h[i2h] / c2h[i2h - 1])
        ret_2h_12 = np.log(c2h[i2h] / c2h[i2h - 12])
        ret_1d_1 = np.log(c1d[i1d] / c1d[i1d - 1])
        ret_1d_7 = np.log(c1d[i1d] / c1d[i1d - 7])
        ret_1d_30 = np.log(c1d[i1d] / c1d[i1d - 30])

        ts = row.forecast_time_utc
        feats.append(
            {
                "ret_5m_1": ret_5m_1,
                "ret_5m_3": ret_5m_3,
                "ret_5m_6": ret_5m_6,
                "ret_5m_12": ret_5m_12,
                "ret_5m_36": ret_5m_36,
                "ret_5m_144": ret_5m_144,
                "rv_1h": rv_1h,
                "rv_6h": rv_6h,
                "rv_24h": rv_24h,
                "hl_range_12": hl_range_12,
                "vol_z_1h_vs_21h": vol_z,
                "ret_1h_1": ret_1h_1,
                "ret_1h_4": ret_1h_4,
                "ret_1h_24": ret_1h_24,
                "ret_2h_1": ret_2h_1,
                "ret_2h_12": ret_2h_12,
                "ret_1d_1": ret_1d_1,
                "ret_1d_7": ret_1d_7,
                "ret_1d_30": ret_1d_30,
                "hour_sin": float(np.sin(2 * np.pi * ts.hour / 24.0)),
                "hour_cos": float(np.cos(2 * np.pi * ts.hour / 24.0)),
                "dow_sin": float(np.sin(2 * np.pi * ts.weekday() / 7.0)),
                "dow_cos": float(np.cos(2 * np.pi * ts.weekday() / 7.0)),
            }
        )
    return pd.DataFrame(feats)


def extract_window_and_stamps(
    bars: pd.DataFrame,
    end_idx: int,
    lookback: int,
    clip: float = 5.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract normalized historical OHLCV+amount window and time stamps strictly <= end_idx."""
    sl = bars.iloc[end_idx - lookback + 1 : end_idx + 1]
    x = sl[FEATURE_COLS].to_numpy(dtype=np.float32)
    ts = sl["open_time"]
    stamps = np.stack(
        [
            ts.dt.minute.to_numpy(dtype=np.float32),
            ts.dt.hour.to_numpy(dtype=np.float32),
            ts.dt.weekday.to_numpy(dtype=np.float32),
            ts.dt.day.to_numpy(dtype=np.float32),
            ts.dt.month.to_numpy(dtype=np.float32),
        ],
        axis=1,
    )
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    x_norm = np.clip((x - mean) / (std + 1e-5), -clip, clip)
    return x_norm, stamps, mean, std


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--data-dir", default=r"D:\kronons ann\research\data")
    parser.add_argument("--forecast-start", default="2024-07-01T00:00:00Z")
    parser.add_argument("--stride-minutes", type=int, default=60)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    proc_dir = data_dir / "processed"
    meta_dir = data_dir / "metadata"
    cfg = MTFConfig(forecast_start_utc=args.forecast_start, stride_minutes=args.stride_minutes)

    split_report: dict[str, Any] = {"config": cfg.__dict__, "symbols": {}}
    for sym in args.symbols:
        b5 = pd.read_parquet(proc_dir / f"{sym}_5m.parquet")
        b1h = pd.read_parquet(proc_dir / f"{sym}_1h.parquet")
        b2h = pd.read_parquet(proc_dir / f"{sym}_2h.parquet")
        b1d = pd.read_parquet(proc_dir / f"{sym}_1d.parquet")

        idx_df = build_causal_index(b5, b1h, b2h, b1d, cfg, sym)
        skipped = idx_df.attrs["skipped"]
        idx_df, meta = assign_purged_chronological_splits(idx_df, cfg.train_ratio, cfg.val_ratio)
        meta["skipped"] = skipped

        feats = compute_causal_tabular_features(b5, b1h, b2h, b1d, idx_df)
        full_df = pd.concat([idx_df, feats], axis=1)
        out_path = proc_dir / f"{sym}_mtf_index.parquet"
        full_df.to_parquet(out_path, index=False)
        meta["index_parquet"] = str(out_path)
        meta["target_stats_by_split"] = {
            s: {
                "mean": float(full_df.loc[full_df["split"] == s, "target_log_ret"].mean()),
                "std": float(full_df.loc[full_df["split"] == s, "target_log_ret"].std()),
                "mae_zero": float(full_df.loc[full_df["split"] == s, "target_log_ret"].abs().mean()),
                "rmse_zero": float(np.sqrt((full_df.loc[full_df["split"] == s, "target_log_ret"] ** 2).mean())),
                "pct_positive": float(100.0 * (full_df.loc[full_df["split"] == s, "target_log_ret"] > 0).mean()),
                "pct_zero": float(100.0 * (full_df.loc[full_df["split"] == s, "target_log_ret"] == 0).mean()),
            }
            for s in ["train", "val", "test"]
        }
        split_report["symbols"][sym] = meta
        print(f"[{sym}] Aligned={meta['total_aligned_rows']:,} | splits={meta['counts']} | skipped={skipped}")

    with open(meta_dir / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(split_report, f, indent=2)
    print(f"Saved split manifest -> {meta_dir / 'split_manifest.json'}")


if __name__ == "__main__":
    main()
