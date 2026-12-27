"""V3 feature extraction:
1. Completes missing Kronos-small s1stats (2h, 1d) + extracts 1-step greedy decoded
   predicted next-candle return proxy across all 7 timeframes (saved separately so v1/v2 untouched).
2. Extracts frozen Kronos-base (102.3M, largest open-source Kronos!) last-token embeddings
   (d_model = 832) + s1stats into research/cache/features_base/<SYMBOL>/.

Strictly causal: every window ends at bar_end_utc <= forecast_time_utc.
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
import torch.nn.functional as F  # noqa: E402
from model import Kronos, KronosTokenizer  # noqa: E402
from preprocessing.build_datasets import FEATURE_COLS  # noqa: E402

DATA_DIR = Path(r"D:\kronons ann\research\data\processed")
CACHE_SMALL = Path(r"D:\kronons ann\research\cache\features")
CACHE_BASE = Path(r"D:\kronons ann\research\cache\features_base")

TF_SPECS_SMALL = [
    ("5m",  "idx_5m_end",  256, 64),
    ("15m", "idx_15m_end", 128, 128),
    ("30m", "idx_30m_end", 128, 128),
    ("1h",  "idx_1h_end",  128, 128),
    ("2h",  "idx_2h_end",   96, 128),
    ("4h",  "idx_4h_end",   96, 128),
    ("1d",  "idx_1d_end",   90, 128),
]

# Kronos-base (102.3M, 12 layers, d=832) uses smaller batches on 8 GB VRAM
TF_SPECS_BASE = [
    ("5m",  "idx_5m_end",  256, 32),
    ("15m", "idx_15m_end", 128, 64),
    ("30m", "idx_30m_end", 128, 64),
    ("1h",  "idx_1h_end",  128, 64),
    ("2h",  "idx_2h_end",   96, 64),
    ("4h",  "idx_4h_end",   96, 64),
    ("1d",  "idx_1d_end",   90, 64),
]


def _stamps(bars: pd.DataFrame) -> np.ndarray:
    ts = bars["open_time"]
    return np.stack([
        ts.dt.minute.to_numpy(dtype=np.float32),
        ts.dt.hour.to_numpy(dtype=np.float32),
        ts.dt.weekday.to_numpy(dtype=np.float32),
        ts.dt.day.to_numpy(dtype=np.float32),
        ts.dt.month.to_numpy(dtype=np.float32),
    ], axis=1)


def extract_tf(
    tokenizer: KronosTokenizer,
    model: Kronos,
    bars: pd.DataFrame,
    end_indices: np.ndarray,
    lookback: int,
    batch_size: int,
    save_emb: bool,
    save_greedy_ret: bool,
    clip: float = 5.0,
    device: str = "cuda",
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None, dict]:
    vals = bars[FEATURE_COLS].to_numpy(dtype=np.float32)
    stamps_all = _stamps(bars)
    n = len(end_indices)
    d = model.d_model

    h_last = np.empty((n, d), dtype=np.float16) if save_emb else None
    s1_stats = np.empty((n, 4), dtype=np.float32)
    # 1-step greedy decoded next-bar OHLC signals: [pred_ret_close, pred_ret_body, pred_range, pred_vol_z]
    g_feats = np.empty((n, 4), dtype=np.float32) if save_greedy_ret else None

    torch.cuda.empty_cache()
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            b_idx = end_indices[start:end]
            bsz = len(b_idx)
            x_b = np.empty((bsz, lookback, len(FEATURE_COLS)), dtype=np.float32)
            s_b = np.empty((bsz, lookback, 5), dtype=np.float32)
            means = np.empty((bsz, 6), dtype=np.float32)
            stds = np.empty((bsz, 6), dtype=np.float32)
            last_close = np.empty(bsz, dtype=np.float32)
            for j, ei in enumerate(b_idx):
                seg = vals[ei - lookback + 1 : ei + 1]
                m = seg.mean(axis=0)
                sd = seg.std(axis=0)
                means[j] = m
                stds[j] = sd
                last_close[j] = max(seg[-1, 3], 1e-8)
                x_b[j] = np.clip((seg - m) / (sd + 1e-5), -clip, clip)
                s_b[j] = stamps_all[ei - lookback + 1 : ei + 1]

            x_t = torch.from_numpy(x_b).to(device, non_blocking=True)
            s_t = torch.from_numpy(s_b).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")):
                tp, tq = tokenizer.encode(x_t, half=True)
                s1_logits, ctx = model.decode_s1(tp, tq, s_t)
                if save_greedy_ret:
                    pred_s1 = torch.argmax(s1_logits[:, -1, :], dim=-1, keepdim=True)
                    s2_logits = model.decode_s2(ctx, pred_s1)
                    pred_s2 = torch.argmax(s2_logits[:, -1, :], dim=-1, keepdim=True)
                    full_s1 = torch.cat([tp, pred_s1], dim=1)
                    full_s2 = torch.cat([tq, pred_s2], dim=1)
                    z_dec = tokenizer.decode([full_s1, full_s2], half=True)
                    pred_norm = z_dec[:, -1, :].float().cpu().numpy()

            lg = s1_logits[:, -1, :].float()
            probs = F.softmax(lg, dim=-1)
            ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
            top5, _ = torch.topk(probs, k=5, dim=-1)
            st = torch.stack([ent, top5[:, 0], top5.sum(dim=-1), lg.std(dim=-1)], dim=-1)
            s1_stats[start:end] = st.cpu().numpy()

            if save_emb and h_last is not None:
                h_last[start:end] = ctx[:, -1, :].float().cpu().numpy().astype(np.float16)

            if save_greedy_ret and g_feats is not None:
                # Denormalize predicted next bar OHLCV
                pred_raw = pred_norm * (stds + 1e-5) + means
                po = np.maximum(pred_raw[:, 0], 1e-8)
                ph = np.maximum(pred_raw[:, 1], 1e-8)
                pl = np.maximum(pred_raw[:, 2], 1e-8)
                pc = np.maximum(pred_raw[:, 3], 1e-8)
                g_feats[start:end, 0] = np.clip(np.log(pc / last_close), -0.15, 0.15)
                g_feats[start:end, 1] = np.clip(np.log(pc / po), -0.15, 0.15)
                g_feats[start:end, 2] = np.clip(np.log(np.maximum(ph, pl) / np.minimum(ph, pl)), 0.0, 0.30)
                g_feats[start:end, 3] = np.clip(pred_norm[:, 4], -5.0, 5.0)

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return h_last, s1_stats, g_feats, {
        "n_windows": int(n),
        "lookback": int(lookback),
        "elapsed_sec": round(dt, 2),
        "windows_per_sec": round(n / max(dt, 1e-6), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["small_aux", "base", "all"], default="all")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(device).eval()
    for p in tokenizer.parameters():
        p.requires_grad = False

    if args.part in ("small_aux", "all"):
        print("\n=== PART 1: Kronos-small missing s1stats (2h, 1d) + 1-step greedy decoded next-bar (all 7 TFs) ===")
        model_s = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(device).eval()
        for p in model_s.parameters():
            p.requires_grad = False
        s_meta = {}
        for sym in ("BTCUSDT", "ETHUSDT"):
            out_d = CACHE_SMALL / sym
            idx_df = pd.read_parquet(DATA_DIR / f"{sym}_mtf_v2_index.parquet")
            s_meta[sym] = {}
            for tf, col, lb, bs in TF_SPECS_SMALL:
                bars = pd.read_parquet(DATA_DIR / f"{sym}_{tf}.parquet")
                _, s1s, gf, st = extract_tf(
                    tokenizer, model_s, bars, idx_df[col].to_numpy(np.int64),
                    lb, bs, save_emb=False, save_greedy_ret=True, device=device,
                )
                if tf in ("2h", "1d"):
                    np.save(out_d / f"s1stats_{tf}.npy", s1s)
                np.save(out_d / f"greedy1_{tf}.npy", gf)
                s_meta[sym][tf] = st
                print(f"  [small {sym} {tf:3s}] {st['elapsed_sec']:.1f}s ({st['windows_per_sec']:.0f} win/s) | greedy mean={gf[:,0].mean()*1e4:+.2f}bps std={gf[:,0].std()*1e4:.1f}bps")
        with open(CACHE_SMALL / "extraction_v3_small_aux.json", "w", encoding="utf-8") as f:
            json.dump(s_meta, f, indent=2)
        del model_s
        torch.cuda.empty_cache()

    if args.part in ("base", "all"):
        print("\n=== PART 2: Kronos-base (102.3M params, d_model=832) frozen embeddings + s1stats + greedy1 ===")
        CACHE_BASE.mkdir(parents=True, exist_ok=True)
        model_b = Kronos.from_pretrained("NeoQuasar/Kronos-base").to(device).eval()
        for p in model_b.parameters():
            p.requires_grad = False
        b_params = sum(p.numel() for p in model_b.parameters())
        print(f"  Loaded Kronos-base: {b_params:,} params, d_model={model_b.d_model}, n_layers={model_b.n_layers}")
        b_meta = {"params": b_params, "d_model": model_b.d_model, "n_layers": model_b.n_layers, "symbols": {}}
        for sym in ("BTCUSDT", "ETHUSDT"):
            out_d = CACHE_BASE / sym
            out_d.mkdir(parents=True, exist_ok=True)
            idx_df = pd.read_parquet(DATA_DIR / f"{sym}_mtf_v2_index.parquet")
            b_meta["symbols"][sym] = {}
            for tf, col, lb, bs in TF_SPECS_BASE:
                bars = pd.read_parquet(DATA_DIR / f"{sym}_{tf}.parquet")
                hl, s1s, gf, st = extract_tf(
                    tokenizer, model_b, bars, idx_df[col].to_numpy(np.int64),
                    lb, bs, save_emb=True, save_greedy_ret=True, device=device,
                )
                np.save(out_d / f"emb_{tf}_last.npy", hl)
                np.save(out_d / f"s1stats_{tf}.npy", s1s)
                np.save(out_d / f"greedy1_{tf}.npy", gf)
                b_meta["symbols"][sym][tf] = st
                print(f"  [base  {sym} {tf:3s}] {st['elapsed_sec']:.1f}s ({st['windows_per_sec']:.0f} win/s) | {hl.nbytes/1e6:.1f} MB | greedy std={gf[:,0].std()*1e4:.1f}bps")
        with open(CACHE_BASE / "extraction_base_summary.json", "w", encoding="utf-8") as f:
            json.dump(b_meta, f, indent=2)
        print("Kronos-base extraction complete!")


if __name__ == "__main__":
    main()
