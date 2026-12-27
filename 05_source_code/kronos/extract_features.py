"""Cache frozen Kronos-small pooled hidden representations for all 4 timeframes.

Extracts the last-token RMS-normed Transformer context vector h[-1] (shape [512] for Kronos-small)
from frozen KronosTokenizer + Kronos-small in eval mode with torch.no_grad().
Also extracts mean-pooled context vector h_mean (shape [512]) as a cached option
for ablation if desired.

Saves memory-mapped .npy arrays under research/cache/features/<SYMBOL>/.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\kronons ann\research\cache\hf")
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", r"D:\kronons ann\research\cache\hf\hub")

KRONOS_REPO = Path(r"D:\kronons ann\research\external\Kronos")
SRC_ROOT = Path(r"D:\kronons ann\research\src")
for p in (str(KRONOS_REPO), str(SRC_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from model import Kronos, KronosTokenizer  # noqa: E402
from preprocessing.build_datasets import FEATURE_COLS, MTFConfig  # noqa: E402


def _precompute_stamps(bars: pd.DataFrame) -> np.ndarray:
    ts = bars["open_time"]
    return np.stack(
        [
            ts.dt.minute.to_numpy(dtype=np.float32),
            ts.dt.hour.to_numpy(dtype=np.float32),
            ts.dt.weekday.to_numpy(dtype=np.float32),
            ts.dt.day.to_numpy(dtype=np.float32),
            ts.dt.month.to_numpy(dtype=np.float32),
        ],
        axis=1,
    )


def extract_timeframe_embeddings(
    tokenizer: KronosTokenizer,
    model: Kronos,
    bars: pd.DataFrame,
    end_indices: np.ndarray,
    lookback: int,
    batch_size: int = 64,
    clip: float = 5.0,
    device: str = "cuda",
    use_amp: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Extract [N, d_model] last-token and mean-pooled representations (float16 on disk / float32 returned)."""
    vals = bars[FEATURE_COLS].to_numpy(dtype=np.float32)
    stamps_all = _precompute_stamps(bars)
    n = len(end_indices)
    d_model = model.d_model

    h_last = np.empty((n, d_model), dtype=np.float16)
    h_mean = np.empty((n, d_model), dtype=np.float16)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_idx = end_indices[start:end]
            bsz = len(b_idx)
            x_b = np.empty((bsz, lookback, len(FEATURE_COLS)), dtype=np.float32)
            s_b = np.empty((bsz, lookback, 5), dtype=np.float32)
            for j, ei in enumerate(b_idx):
                seg = vals[ei - lookback + 1 : ei + 1]
                m = seg.mean(axis=0)
                sd = seg.std(axis=0)
                x_b[j] = np.clip((seg - m) / (sd + 1e-5), -clip, clip)
                s_b[j] = stamps_all[ei - lookback + 1 : ei + 1]

            x_t = torch.from_numpy(x_b).to(device, non_blocking=True)
            s_t = torch.from_numpy(s_b).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.startswith("cuda")):
                tok_pre, tok_post = tokenizer.encode(x_t, half=True)
                _, ctx = model.decode_s1(tok_pre, tok_post, s_t)
            last_vec = ctx[:, -1, :].float().cpu().numpy()
            mean_vec = ctx.float().mean(dim=1).cpu().numpy()
            h_last[start:end] = last_vec.astype(np.float16)
            h_mean[start:end] = mean_vec.astype(np.float16)

            if (start // batch_size) % 50 == 0 and start > 0:
                elapsed = time.perf_counter() - t0
                rate = end / elapsed
                eta = (n - end) / max(rate, 1e-6)
                print(f"    {end:,}/{n:,} ({100*end/n:.1f}%) | {rate:.1f} win/s | ETA {eta:.0f}s")

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    total_s = time.perf_counter() - t0
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device.startswith("cuda") else 0.0
    stats = {
        "n_windows": int(n),
        "lookback": int(lookback),
        "batch_size": int(batch_size),
        "elapsed_sec": float(total_s),
        "windows_per_sec": float(n / max(total_s, 1e-6)),
        "peak_vram_mb": peak_mb,
        "amp_bfloat16": bool(use_amp and device.startswith("cuda")),
    }
    return h_last, h_mean, stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--data-dir", default=r"D:\kronons ann\research\data\processed")
    parser.add_argument("--cache-dir", default=r"D:\kronons ann\research\cache\features")
    parser.add_argument("--batch-size-5m", type=int, default=64)
    parser.add_argument("--batch-size-htf", type=int, default=128)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen Kronos-small & tokenizer on {device}...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(device).eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(device).eval()
    for p in tokenizer.parameters():
        p.requires_grad = False
    for p in model.parameters():
        p.requires_grad = False

    cfg = MTFConfig()
    data_dir = Path(args.data_dir)
    cache_dir = Path(args.cache_dir)
    tf_specs = [
        ("5m", "idx_5m_end", cfg.lookback_5m, args.batch_size_5m),
        ("1h", "idx_1h_end", cfg.lookback_1h, args.batch_size_htf),
        ("2h", "idx_2h_end", cfg.lookback_2h, args.batch_size_htf),
        ("1d", "idx_1d_end", cfg.lookback_1d, args.batch_size_htf),
    ]

    all_stats = {}
    for sym in args.symbols:
        sym_dir = cache_dir / sym
        sym_dir.mkdir(parents=True, exist_ok=True)
        idx_df = pd.read_parquet(data_dir / f"{sym}_mtf_index.parquet")
        print(f"\n[{sym}] Extracting frozen Kronos-small embeddings for {len(idx_df):,} timestamps...")
        sym_stats = {}
        for tf, idx_col, lookback, bs in tf_specs:
            out_last = sym_dir / f"emb_{tf}_last.npy"
            out_mean = sym_dir / f"emb_{tf}_mean.npy"
            bars = pd.read_parquet(data_dir / f"{sym}_{tf}.parquet")
            end_indices = idx_df[idx_col].to_numpy(dtype=np.int64)
            print(f"  [{sym} {tf}] lookback={lookback}, bs={bs}...")
            hl, hm, st = extract_timeframe_embeddings(
                tokenizer, model, bars, end_indices, lookback, batch_size=bs, device=device, use_amp=True
            )
            np.save(out_last, hl)
            np.save(out_mean, hm)
            sym_stats[tf] = st
            print(f"    Saved {out_last.name} ({hl.nbytes/1e6:.1f} MB) in {st['elapsed_sec']:.1f}s | {st['windows_per_sec']:.1f} win/s | peak VRAM {st['peak_vram_mb']:.0f} MB")
        all_stats[sym] = sym_stats
        with open(sym_dir / "extraction_meta.json", "w", encoding="utf-8") as f:
            json.dump({"symbol": sym, "d_model": model.d_model, "timeframes": sym_stats}, f, indent=2)

    with open(cache_dir / "extraction_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)
    print("\nAll frozen feature caches saved!")


if __name__ == "__main__":
    main()
