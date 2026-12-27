"""Extract frozen Kronos-small embeddings for the new 15m, 30m, and 4h timeframes,
plus lightweight s1 next-token uncertainty/entropy features across all 7 timeframes.

Saves to research/cache/features/<SYMBOL>/ (never overwrites v1 emb_5m/1h/2h/1d files!).
"""

from __future__ import annotations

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
import torch.nn.functional as F  # noqa: E402
from model import Kronos, KronosTokenizer  # noqa: E402
from preprocessing.build_datasets import FEATURE_COLS  # noqa: E402

DATA_DIR = Path(r"D:\kronons ann\research\data\processed")
CACHE_DIR = Path(r"D:\kronons ann\research\cache\features")


def _stamps(bars: pd.DataFrame) -> np.ndarray:
    ts = bars["open_time"]
    return np.stack([
        ts.dt.minute.to_numpy(dtype=np.float32),
        ts.dt.hour.to_numpy(dtype=np.float32),
        ts.dt.weekday.to_numpy(dtype=np.float32),
        ts.dt.day.to_numpy(dtype=np.float32),
        ts.dt.month.to_numpy(dtype=np.float32),
    ], axis=1)


def extract_one_tf(
    tokenizer: KronosTokenizer,
    model: Kronos,
    bars: pd.DataFrame,
    end_indices: np.ndarray,
    lookback: int,
    batch_size: int = 128,
    clip: float = 5.0,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    vals = bars[FEATURE_COLS].to_numpy(dtype=np.float32)
    stamps_all = _stamps(bars)
    n = len(end_indices)
    d = model.d_model

    h_last = np.empty((n, d), dtype=np.float16)
    h_mean = np.empty((n, d), dtype=np.float16)
    h_last4 = np.empty((n, d), dtype=np.float16)
    # 4 cheap s1-logit diagnostics: entropy, top1_prob, top5_mass, logit_std
    s1_stats = np.empty((n, 4), dtype=np.float32)

    torch.cuda.empty_cache()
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
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                tp, tq = tokenizer.encode(x_t, half=True)
                s1_logits, ctx = model.decode_s1(tp, tq, s_t)
            lg = s1_logits[:, -1, :].float()
            probs = F.softmax(lg, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            top5, _ = torch.topk(probs, k=5, dim=-1)
            st = torch.stack([ent, top5[:, 0], top5.sum(dim=-1), lg.std(dim=-1)], dim=-1)

            h_last[start:end] = ctx[:, -1, :].float().cpu().numpy().astype(np.float16)
            h_mean[start:end] = ctx.float().mean(dim=1).cpu().numpy().astype(np.float16)
            h_last4[start:end] = ctx[:, -4:, :].float().mean(dim=1).cpu().numpy().astype(np.float16)
            s1_stats[start:end] = st.cpu().numpy()

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return h_last, h_mean, h_last4, s1_stats, {
        "n_windows": int(n),
        "lookback": int(lookback),
        "elapsed_sec": round(dt, 2),
        "windows_per_sec": round(n / max(dt, 1e-6), 1),
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading frozen Kronos-small & tokenizer on {device}...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(device).eval()
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(device).eval()
    for p in tokenizer.parameters():
        p.requires_grad = False
    for p in model.parameters():
        p.requires_grad = False

    # Extract new 15m, 30m, 4h embeddings (plus greedy-next-bar-close proxy / s1 stats on 5m, 1h, 2h, 1d too?
    # Extracting 15m/30m/4h gives all 7 TFs; 5m/1h/2h/1d s1 stats only take ~2 extra min if useful — let's include 5m & 1h s1_stats!)
    tf_specs = [
        ("15m", "idx_15m_end", 128, 128, False),
        ("30m", "idx_30m_end", 128, 128, False),
        ("4h",  "idx_4h_end",   96, 128, False),
        ("5m",  "idx_5m_end",  256,  64, True),  # only refresh s1_stats & last4 (leave v1 emb_5m_last/mean untouched)
        ("1h",  "idx_1h_end",  128, 128, True),
    ]

    summary = {}
    for sym in ("BTCUSDT", "ETHUSDT"):
        sym_dir = CACHE_DIR / sym
        idx_df = pd.read_parquet(DATA_DIR / f"{sym}_mtf_v2_index.parquet")
        summary[sym] = {}
        print(f"\n[{sym}] Extracting v2 frozen Kronos features ({len(idx_df):,} timestamps)...")
        for tf, idx_col, lb, bs, aux_only in tf_specs:
            bars = pd.read_parquet(DATA_DIR / f"{sym}_{tf}.parquet")
            end_i = idx_df[idx_col].to_numpy(np.int64)
            hl, hm, h4, s1s, st = extract_one_tf(tokenizer, model, bars, end_i, lb, batch_size=bs, device=device)
            if not aux_only:
                np.save(sym_dir / f"emb_{tf}_last.npy", hl)
                np.save(sym_dir / f"emb_{tf}_mean.npy", hm)
            np.save(sym_dir / f"emb_{tf}_last4.npy", h4)
            np.save(sym_dir / f"s1stats_{tf}.npy", s1s)
            summary[sym][tf] = st
            print(f"  [{sym} {tf:3s}] lb={lb} | {st['elapsed_sec']:.1f}s ({st['windows_per_sec']:.0f} win/s) | aux_only={aux_only}")

    with open(CACHE_DIR / "extraction_v2_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nV2 feature extraction complete!")


if __name__ == "__main__":
    main()