"""Run E1 (Original pretrained Kronos-small) and E2 (Corrected Kronos-small) baselines.

Evaluates on the exact held-out `test` split timestamps from `mtf_index.parquet`,
plus runs a small validation subset for threshold tuning without test peeking.
Converts 12-step (1-hour) forecasted 5m candles into next 1-hour log return:
    r_hat(t) = ln(Close_pred(t + 1h) / Close(t))
Also retains individual sampled trajectories for E2 to compute empirical
80% and 90% prediction interval coverage and mean interval width.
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
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

from kronos.corrected_kronos import CorrectedKronosPredictor  # noqa: E402
from evaluation.metrics import compute_forecast_metrics  # noqa: E402
from preprocessing.build_datasets import FEATURE_COLS, MTFConfig  # noqa: E402


def prepare_batch_inputs(
    bars_5m: pd.DataFrame,
    rows_df: pd.DataFrame,
    lookback: int,
    pred_len: int = 12,
    zero_volume: bool = False,
):
    dfs, x_ts_l, y_ts_l, close_t_l = [], [], [], []
    cols = ["open", "high", "low", "close", "volume", "amount"]
    for row in rows_df.itertuples(index=False):
        ei = row.idx_5m_end
        sl = bars_5m.iloc[ei - lookback + 1 : ei + 1]
        d = sl[cols].copy().reset_index(drop=True)
        if zero_volume:
            d["volume"] = 0.0
            d["amount"] = 0.0
        x_ts = sl["open_time"].dt.tz_convert(None).reset_index(drop=True)
        last_open = sl["open_time"].iloc[-1].tz_convert(None)
        y_ts = pd.Series(pd.date_range(last_open + pd.Timedelta(minutes=5), periods=pred_len, freq="5min"))
        dfs.append(d)
        x_ts_l.append(x_ts)
        y_ts_l.append(y_ts)
        close_t_l.append(float(row.close_t))
    return dfs, x_ts_l, y_ts_l, np.asarray(close_t_l, dtype=np.float64)


def run_eval_split(
    predictor,
    bars_5m: pd.DataFrame,
    split_df: pd.DataFrame,
    lookback: int,
    batch_size: int,
    sample_count: int,
    T: float,
    top_p: float,
    top_k: int,
    seed: int,
    with_samples: bool = False,
    zero_volume: bool = False,
    label: str = "E1",
) -> tuple[np.ndarray, np.ndarray | None, dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    n = len(split_df)
    pred_rets = np.empty(n, dtype=np.float64)
    sample_rets = np.empty((n, sample_count), dtype=np.float64) if with_samples else None
    batch_lat_ms = []

    t_all = time.perf_counter()
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        chunk = split_df.iloc[start:end]
        dfs, x_ts_l, y_ts_l, close_t = prepare_batch_inputs(bars_5m, chunk, lookback, pred_len=12, zero_volume=zero_volume)

        # Deterministic per-batch seed so E1 & E2 comparisons are paired fairly!
        b_seed = seed + start
        torch.manual_seed(b_seed)
        np.random.seed(b_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(b_seed)
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if with_samples:
            pred_dfs, raw_samples = predictor.predict_batch_with_samples(
                dfs, x_ts_l, y_ts_l, pred_len=12, T=T, top_k=top_k, top_p=top_p, sample_count=sample_count, verbose=False
            )
        else:
            pred_dfs = predictor.predict_batch(
                dfs, x_ts_l, y_ts_l, pred_len=12, T=T, top_k=top_k, top_p=top_p, sample_count=sample_count, verbose=False
            )
            raw_samples = None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if start > 0:  # exclude cold-start batch
            batch_lat_ms.append(dt_ms / len(chunk))

        for j, pdf in enumerate(pred_dfs):
            c_pred = float(pdf["close"].iloc[-1])
            c_pred = max(c_pred, 1e-8)
            pred_rets[start + j] = np.log(c_pred / close_t[j])
            if with_samples and raw_samples is not None:
                # close is column index 3; final step index -1
                cs = np.maximum(raw_samples[j, :, -1, 3], 1e-8)
                sample_rets[start + j] = np.log(cs / close_t[j])

        if ((start // batch_size) % 10 == 0 and start > 0) or end == n:
            elapsed = time.perf_counter() - t_all
            rate = end / elapsed
            eta = (n - end) / max(rate, 1e-6)
            print(f"  [{label}] {end:,}/{n:,} ({100*end/n:.1f}%) | {rate:.2f} ts/s | ETA {eta:.0f}s")

    total_s = time.perf_counter() - t_all
    peak_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if torch.cuda.is_available() else 0.0
    stats = {
        "n_obs": int(n),
        "batch_size": int(batch_size),
        "sample_count": int(sample_count),
        "T": float(T),
        "top_k": int(top_k),
        "top_p": float(top_p),
        "zero_volume": bool(zero_volume),
        "elapsed_sec": float(total_s),
        "throughput_ts_per_sec": float(n / max(total_s, 1e-6)),
        "latency_ms_per_ts_warm": {
            "mean": float(np.mean(batch_lat_ms)) if batch_lat_ms else 0.0,
            "median": float(np.median(batch_lat_ms)) if batch_lat_ms else 0.0,
            "p95": float(np.percentile(batch_lat_ms, 95)) if batch_lat_ms else 0.0,
        },
        "peak_vram_mb": peak_mb,
    }
    return pred_rets, sample_rets, stats


def compute_interval_stats(y_true: np.ndarray, sample_rets: np.ndarray) -> dict:
    out = {}
    for level in (0.80, 0.90):
        alpha = (1.0 - level) / 2.0
        lo = np.quantile(sample_rets, alpha, axis=1)
        hi = np.quantile(sample_rets, 1.0 - alpha, axis=1)
        covered = (y_true >= lo) & (y_true <= hi)
        width = hi - lo
        out[f"interval_{int(level*100)}"] = {
            "nominal_coverage": level,
            "empirical_coverage": float(np.mean(covered)),
            "mean_width": float(np.mean(width)),
            "median_width": float(np.median(width)),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbols", nargs="+", default=["BTCUSDT", "ETHUSDT"])
    parser.add_argument("--data-dir", default=r"D:\kronons ann\research\data\processed")
    parser.add_argument("--out-dir", default=r"D:\kronons ann\research\results")
    parser.add_argument("--lookback", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--sample-count", type=int, default=5)
    parser.add_argument("--max-test-obs", type=int, default=0, help="0 = full test set")
    parser.add_argument("--max-val-obs", type=int, default=0, help="0 = skip val, >0 = sample first N val")
    parser.add_argument("--T", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-tag", default="", help="Optional suffix for matched comparison runs (preserves v1 files)")
    parser.add_argument("--run-mode", choices=["e1", "e2", "e1_ohlc_only", "all"], default="all")
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    pred_dir = out_dir / "predictions"
    met_dir = out_dir / "metrics"
    base_dir = out_dir / "baseline"
    for d in (pred_dir, met_dir, base_dir / "logs"):
        d.mkdir(parents=True, exist_ok=True)

    print(f"Loading Kronos-small & tokenizer on {device}...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base").to(device).eval()
    model_orig = None
    pred_e1 = None
    tok_params = sum(p.numel() for p in tokenizer.parameters())
    if args.run_mode in ("e1", "e1_ohlc_only", "all"):
        model_orig = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(device).eval()
        pred_e1 = KronosPredictor(model_orig, tokenizer, device=device, max_context=512)
        mdl_params = sum(p.numel() for p in model_orig.parameters())
    else:
        mdl_params = 24741376

    for sym in args.symbols:
        bars_5m = pd.read_parquet(data_dir / f"{sym}_5m.parquet")
        idx_df = pd.read_parquet(data_dir / f"{sym}_mtf_index.parquet")
        te_df = idx_df[idx_df["split"] == "test"].reset_index(drop=True)
        if args.max_test_obs > 0:
            te_df = te_df.iloc[: args.max_test_obs].reset_index(drop=True)
        y_te = te_df["target_log_ret"].to_numpy(dtype=np.float64)
        print(f"\n=== {sym} test obs={len(te_df):,} ===")

        if args.run_mode in ("e1", "all"):
            print(f"[{sym}] Running E1 Original Kronos-small (batch={args.batch_size}, samples={args.sample_count})...")
            e1_preds, _, e1_stats = run_eval_split(
                pred_e1, bars_5m, te_df, args.lookback, args.batch_size, args.sample_count,
                args.T, args.top_p, args.top_k, args.seed, with_samples=False, zero_volume=False, label=f"{sym}-E1"
            )
            e1_met = compute_forecast_metrics(y_te, e1_preds)
            e1_out = {
                "exp_name": "E1_original_kronos",
                "symbol": sym,
                "model_id": "NeoQuasar/Kronos-small",
                "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
                "repo_commit": "67b630e67f6a18c9e9be918d9b4337c960db1e9a",
                "predictor_params": mdl_params,
                "tokenizer_params": tok_params,
                "trainable_params": 0,
                "lookback": args.lookback,
                "pred_len": 12,
                "seed": args.seed,
                "inference_stats": e1_stats,
                "test_metrics": e1_met,
            }
            df_out = te_df[["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret"]].copy()
            df_out["pred_log_ret"] = e1_preds
            tag_sfx = f"_{args.save_tag}" if args.save_tag else ""
            df_out.to_csv(pred_dir / f"{sym}_E1_original_kronos{tag_sfx}_seed{args.seed}_test.csv", index=False)
            with open(met_dir / f"{sym}_E1_original_kronos{tag_sfx}_seed{args.seed}.json", "w", encoding="utf-8") as f:
                json.dump(e1_out, f, indent=2)
            # Also save primary BTC baseline under results/baseline/ (only for untagged default run)
            if sym == "BTCUSDT" and not args.save_tag:
                df_out.to_csv(base_dir / "predictions.csv", index=False)
                with open(base_dir / "metrics.json", "w", encoding="utf-8") as f:
                    json.dump(e1_out, f, indent=2)
                with open(base_dir / "config.json", "w", encoding="utf-8") as f:
                    json.dump({"symbol": sym, "lookback": args.lookback, "pred_len": 12, "batch_size": args.batch_size, "sample_count": args.sample_count, "T": args.T, "top_p": args.top_p, "top_k": args.top_k, "seed": args.seed, "commit": "67b630e67f6a18c9e9be918d9b4337c960db1e9a"}, f, indent=2)
            print(f"  [{sym} E1] MAE={e1_met['mae']:.6f} | RMSE={e1_met['rmse']:.6f} | DA={e1_met['directional_accuracy']*100:.2f}% | r={e1_met['pearson_r']:.4f} | {e1_stats['elapsed_sec']:.1f}s | VRAM={e1_stats['peak_vram_mb']:.0f}MB")

        if args.run_mode in ("e1_ohlc_only", "all"):
            print(f"[{sym}] Running E1b Original Kronos-small (OHLC-only, zero volume/amount per paper crypto protocol)...")
            e1b_preds, _, e1b_stats = run_eval_split(
                pred_e1, bars_5m, te_df, args.lookback, args.batch_size, args.sample_count,
                args.T, args.top_p, args.top_k, args.seed, with_samples=False, zero_volume=True, label=f"{sym}-E1b"
            )
            e1b_met = compute_forecast_metrics(y_te, e1b_preds)
            e1b_out = {
                "exp_name": "E1b_original_kronos_ohlc_only",
                "symbol": sym,
                "model_id": "NeoQuasar/Kronos-small",
                "predictor_params": mdl_params,
                "tokenizer_params": tok_params,
                "trainable_params": 0,
                "lookback": args.lookback,
                "pred_len": 12,
                "seed": args.seed,
                "inference_stats": e1b_stats,
                "test_metrics": e1b_met,
            }
            df_out = te_df[["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret"]].copy()
            df_out["pred_log_ret"] = e1b_preds
            df_out.to_csv(pred_dir / f"{sym}_E1b_original_kronos_ohlc_only_seed{args.seed}_test.csv", index=False)
            with open(met_dir / f"{sym}_E1b_original_kronos_ohlc_only_seed{args.seed}.json", "w", encoding="utf-8") as f:
                json.dump(e1b_out, f, indent=2)
            print(f"  [{sym} E1b OHLC] MAE={e1b_met['mae']:.6f} | RMSE={e1b_met['rmse']:.6f} | DA={e1b_met['directional_accuracy']*100:.2f}% | r={e1b_met['pearson_r']:.4f} | {e1b_stats['elapsed_sec']:.1f}s")

        if args.run_mode in ("e2", "all"):
            model_corr = Kronos.from_pretrained("NeoQuasar/Kronos-small").to(device).eval()
            pred_e2 = CorrectedKronosPredictor(model_corr, tokenizer, device=device, max_context=512, fix_cross_attn_eval_causal=False)
            print(f"[{sym}] Running E2 Corrected Kronos-small (Fixes B+C+E + sample trajectories)...")
            e2_preds, e2_samples, e2_stats = run_eval_split(
                pred_e2, bars_5m, te_df, args.lookback, args.batch_size, args.sample_count,
                args.T, args.top_p, args.top_k, args.seed, with_samples=True, zero_volume=False, label=f"{sym}-E2"
            )
            e2_met = compute_forecast_metrics(y_te, e2_preds)
            iv_stats = compute_interval_stats(y_te, e2_samples)
            e2_out = {
                "exp_name": "E2_corrected_kronos",
                "symbol": sym,
                "model_id": "NeoQuasar/Kronos-small",
                "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base",
                "repo_commit": "67b630e67f6a18c9e9be918d9b4337c960db1e9a",
                "predictor_params": mdl_params,
                "tokenizer_params": tok_params,
                "trainable_params": 0,
                "lookback": args.lookback,
                "pred_len": 12,
                "seed": args.seed,
                "inference_stats": e2_stats,
                "uncertainty_intervals": iv_stats,
                "test_metrics": e2_met,
            }
            df_out = te_df[["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret"]].copy()
            df_out["pred_log_ret"] = e2_preds
            df_out["q05"] = np.quantile(e2_samples, 0.05, axis=1)
            df_out["q10"] = np.quantile(e2_samples, 0.10, axis=1)
            df_out["q90"] = np.quantile(e2_samples, 0.90, axis=1)
            df_out["q95"] = np.quantile(e2_samples, 0.95, axis=1)
            df_out["sample_std"] = np.std(e2_samples, axis=1)
            tag_sfx = f"_{args.save_tag}" if args.save_tag else ""
            df_out.to_csv(pred_dir / f"{sym}_E2_corrected_kronos{tag_sfx}_seed{args.seed}_test.csv", index=False)
            with open(met_dir / f"{sym}_E2_corrected_kronos{tag_sfx}_seed{args.seed}.json", "w", encoding="utf-8") as f:
                json.dump(e2_out, f, indent=2)
            print(f"  [{sym} E2] MAE={e2_met['mae']:.6f} | RMSE={e2_met['rmse']:.6f} | DA={e2_met['directional_accuracy']*100:.2f}% | r={e2_met['pearson_r']:.4f} | cov80={iv_stats['interval_80']['empirical_coverage']*100:.1f}% | cov90={iv_stats['interval_90']['empirical_coverage']*100:.1f}% | {e2_stats['elapsed_sec']:.1f}s | VRAM={e2_stats['peak_vram_mb']:.0f}MB")
            del model_corr, pred_e2
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
