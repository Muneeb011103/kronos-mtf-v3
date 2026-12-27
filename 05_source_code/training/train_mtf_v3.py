"""Kronos-MTF v3 Walk-Forward CV & Final Locked Test Pipeline.

Fixes ALL real bugs found in v2:
1. AdamW param groups: weight_decay=0.0 on biases, LayerNorms, embeddings, skip_scale, corr_bias_scale!
2. Proper EMA decay (0.995 with ramp-up min(decay, (1+step)/(10+step))) — averages ~1 epoch, not 12 batches!
3. Linear LR warmup (2 epochs LinearLR -> CosineAnnealingLR via SequentialLR).
4. Balanced UP/DOWN loss (`pos_weight = n_neg / n_pos` computed strictly on train!) + per-asset skip bias!
5. Complete s1stats for ALL 7 timeframes (incl. 2h & 1d) + optional 1-step greedy decoded next-bar OHLC!
6. Removes duplicate raw cosine-similarity input inside GatedFiLM (clean ablation option).
7. Benchmarks BOTH frozen Kronos-small (24.7M, d=512) AND Kronos-base (102.3M, d=832, largest public Kronos!).

Zero test-set peeking in `--phase cv`. Only `--phase final` touches `split == 'test'`.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

SRC_ROOT = Path(r"D:\kronons ann\research\src")
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from architectures.kronos_mtf_v3 import (  # noqa: E402
    KronosMTFv3CorrTransformer,
    KronosMTFv3GatedFiLM,
    build_adamw_param_groups,
    count_trainable,
)
from training.run_v2_final import mcnemar_test, sim_simple  # noqa: E402
from training.train_mtf_v2 import (  # noqa: E402
    ALL_7_TFS,
    DATA_DIR,
    META_DIR,
    SYMBOLS,
    build_corr_features_np,
    eval_probs,
    make_expanding_folds,
    set_seed,
)

CACHE_SMALL = Path(r"D:\kronons ann\research\cache\features")
CACHE_BASE = Path(r"D:\kronons ann\research\cache\features_base")
OUT_V3 = Path(r"D:\kronons ann\research\results\v3")
CKPT_V3 = Path(r"D:\kronons ann\research\models\checkpoints_v3")
RES_V1 = Path(r"D:\kronons ann\research\results")
RES_V2 = RES_V1 / "v2"
SEEDS_5 = (42, 123, 2026, 777, 999)


def load_v3_bundle(backbone: str = "small", include_test: bool = False) -> dict[str, Any]:
    cache_dir = CACHE_SMALL if backbone == "small" else CACHE_BASE
    meta = json.load(open(META_DIR / "v2_dataset_meta.json", encoding="utf-8"))
    feat_cols = meta["BTCUSDT"]["v2_feature_cols"]
    data: dict[str, Any] = {"backbone": backbone, "feat_cols": feat_cols, "symbols": {}}
    for sym in SYMBOLS:
        df = pd.read_parquet(DATA_DIR / f"{sym}_mtf_v2_index.parquet")
        mask = np.ones(len(df), dtype=bool) if include_test else (df["split"].to_numpy() != "test")
        sub = df.loc[mask].reset_index(drop=True)
        row_idx = np.where(mask)[0]

        embs: dict[str, np.ndarray] = {}
        s1_parts = []
        g_parts = []
        for tf in ALL_7_TFS:
            embs[tf] = np.load(cache_dir / sym / f"emb_{tf}_last.npy")[row_idx].astype(np.float32)
            s1_parts.append(np.load(cache_dir / sym / f"s1stats_{tf}.npy")[row_idx].astype(np.float32))
            gp = cache_dir / sym / f"greedy1_{tf}.npy"
            if gp.exists():
                g_parts.append(np.load(gp)[row_idx].astype(np.float32))

        data["symbols"][sym] = {
            "df": sub,
            "embs": embs,
            "s1": np.concatenate(s1_parts, axis=1),  # ALL 7 TFs -> 28 dims!
            "greedy": np.concatenate(g_parts, axis=1) if g_parts else np.zeros((len(sub), 0), dtype=np.float32),
            "tab": sub[feat_cols].to_numpy(dtype=np.float32),  # 108 dims
            "y": sub["target_log_ret"].to_numpy(dtype=np.float64),
            "y_lag5m": sub["target_log_ret_lag5m"].to_numpy(dtype=np.float64),
            "split": sub["split"].to_numpy(),
            "time": sub["forecast_time_utc"].to_numpy(),
        }
    return data


def _build_aux_tab(sd: dict[str, Any], tfs: tuple[str, ...], use_tab: bool, use_s1: bool, use_greedy: bool, use_raw_corr: bool) -> np.ndarray:
    parts = []
    if use_raw_corr and len(tfs) >= 2:
        # Adapt to v3 embs dict naming (raw keys = tf)
        vecs, norms = [], []
        for tf in tfs:
            v = sd["embs"][tf]
            nr = np.linalg.norm(v, axis=1, keepdims=True)
            vecs.append(v / np.maximum(nr, 1e-8))
            norms.append(nr)
        for i in range(len(tfs)):
            for j in range(i + 1, len(tfs)):
                parts.append(np.sum(vecs[i] * vecs[j], axis=1, keepdims=True))
        for i in range(len(tfs) - 1):
            parts.append(np.log(np.maximum(norms[i], 1e-6) / np.maximum(norms[i + 1], 1e-6)))
    if use_tab:
        parts.append(sd["tab"])
    if use_s1:
        parts.append(sd["s1"])
    if use_greedy:
        parts.append(sd["greedy"])
    if not parts:
        return np.zeros((len(sd["y"]), 0), dtype=np.float32)
    return np.concatenate(parts, axis=1).astype(np.float32)


def gpu_logreg_balanced_cv(
    data: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray, str]],
    name: str,
    tfs: tuple[str, ...],
    c_val: float = 1e-4,
    balanced: bool = True,
) -> dict[str, Any]:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fms = []
    for tr_i, va_i, fname in folds:
        Xb = np.concatenate([data["symbols"]["BTCUSDT"]["embs"][tf] for tf in tfs], axis=1)
        Xe = np.concatenate([data["symbols"]["ETHUSDT"]["embs"][tf] for tf in tfs], axis=1)
        Xtr_r = np.concatenate([Xb[tr_i], Xe[tr_i]], axis=0)
        ytr_r = np.concatenate([data["symbols"]["BTCUSDT"]["y"][tr_i], data["symbols"]["ETHUSDT"]["y"][tr_i]], axis=0)
        sc = StandardScaler().fit(Xtr_r)
        Xt = torch.from_numpy(np.clip(sc.transform(Xtr_r), -6.0, 6.0).astype(np.float32)).to(dev)
        yb = (ytr_r > 0).astype(np.float32)
        yt = torch.from_numpy(yb).to(dev)
        pw = float((1.0 - yb).sum() / max(yb.sum(), 1.0)) if balanced else 1.0
        pos_w = torch.tensor(pw, device=dev)
        n_s, d_f = Xt.shape
        w_p = torch.zeros(d_f, device=dev, requires_grad=True)
        b_p = torch.zeros(1, device=dev, requires_grad=True)
        l2_c = float(1.0 / max(c_val, 1e-12))
        opt = torch.optim.LBFGS([w_p, b_p], lr=1.0, max_iter=70, line_search_fn="strong_wolfe")
        def _cl():
            opt.zero_grad()
            lg = Xt @ w_p + b_p
            loss = (F.binary_cross_entropy_with_logits(lg, yt, pos_weight=pos_w, reduction="sum") + 0.5 * l2_c * (w_p * w_p).sum()) / n_s
            loss.backward()
            return loss
        opt.step(_cl)
        with torch.no_grad():
            for sym, Xall in [("BTCUSDT", Xb), ("ETHUSDT", Xe)]:
                Xv = torch.from_numpy(np.clip(sc.transform(Xall[va_i]), -6.0, 6.0).astype(np.float32)).to(dev)
                pv = torch.sigmoid(Xv @ w_p + b_p).cpu().numpy()
                sd = data["symbols"][sym]
                fms.append({"fold": fname, "symbol": sym, **eval_probs(sd["y"][va_i], pv, sd["y_lag5m"][va_i])})
    df_f = pd.DataFrame(fms)
    f4 = df_f[df_f["fold"] == "F4_exact_val"]
    return {
        "name": name, "backbone": data["backbone"], "trainable_params": sum(data["symbols"]["BTCUSDT"]["embs"][tf].shape[1] for tf in tfs) + 1,
        "cv_da_mean": float(df_f["da"].mean()), "cv_da_btc": float(df_f[df_f["symbol"]=="BTCUSDT"]["da"].mean()),
        "cv_da_eth": float(df_f[df_f["symbol"]=="ETHUSDT"]["da"].mean()), "cv_ic_mean": float(df_f["ic"].mean()),
        "cv_auc_mean": float(df_f["auc"].mean()), "cv_da_lag5m_mean": float(df_f["da_lag5m"].mean()),
        "cv_ic_lag5m_mean": float(df_f["ic_lag5m"].mean()), "f4_da_mean": float(f4["da"].mean()),
        "pred_up_mean": float(df_f["pred_up_pct"].mean()), "folds": fms,
    }


def train_v3_fold(
    data: dict[str, Any],
    tr_i: np.ndarray,
    va_i: np.ndarray,
    arch: str,
    tfs: tuple[str, ...],
    use_tab: bool,
    use_s1: bool,
    use_greedy: bool,
    use_raw_corr: bool,
    seed: int,
    device: str,
    lr: float = 6e-4,
    weight_decay: float = 0.4,
    epochs: int = 30,
    warmup_epochs: int = 2,
    batch_size: int = 256,
    dropout: float = 0.55,
    noise_std: float = 0.10,
    label_smooth: float = 0.04,
    aux_ret_w: float = 0.05,
    ema_decay: float = 0.995,
    use_pos_weight: bool = True,
    proj_dim: int = 48,
    tab_dim: int = 48,
    d_model: int = 64,
    patience: int = 9,
    eval_indices: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any], int]:
    set_seed(seed)
    syms = SYMBOLS

    tab_raw = {s: _build_aux_tab(data["symbols"][s], tfs, use_tab, use_s1, use_greedy, use_raw_corr) for s in syms}
    # Fit scalers STRICTLY on tr_i!
    tf_sc = {}
    for tf in tfs:
        cat = np.concatenate([data["symbols"][s]["embs"][tf][tr_i] for s in syms], axis=0).astype(np.float64)
        tf_sc[tf] = (cat.mean(axis=0).astype(np.float32), (cat.std(axis=0) + 1e-6).astype(np.float32))
    n_tab = tab_raw[syms[0]].shape[1]
    if n_tab > 0:
        tcat = np.concatenate([tab_raw[s][tr_i] for s in syms], axis=0).astype(np.float64)
        t_mu, t_sd = tcat.mean(axis=0).astype(np.float32), (tcat.std(axis=0) + 1e-6).astype(np.float32)
    else:
        t_mu, t_sd = None, None

    def _pack(idxs: np.ndarray):
        tfd = {}
        for tf in tfs:
            mu, sd = tf_sc[tf]
            arr = np.concatenate([np.clip((data["symbols"][s]["embs"][tf][idxs] - mu) / sd, -6.0, 6.0) for s in syms], axis=0)
            tfd[tf] = torch.from_numpy(arr).to(device)
        tab_t = (
            torch.from_numpy(np.concatenate([np.clip((tab_raw[s][idxs] - t_mu) / t_sd, -6.0, 6.0) for s in syms], axis=0)).to(device)
            if n_tab > 0 else None
        )
        aid = torch.from_numpy(np.concatenate([np.full(len(idxs), i, dtype=np.int64) for i in range(len(syms))])).to(device)
        y = torch.from_numpy(np.concatenate([data["symbols"][s]["y"][idxs] for s in syms]).astype(np.float32)).to(device)
        return tfd, tab_t, aid, y

    tr_tf, tr_tab, tr_aid, tr_y = _pack(tr_i)
    va_tf, va_tab, va_aid, va_y = _pack(va_i)
    n_tr = len(tr_y)

    # Targets + strictly train-computed pos_weight (FIX #4!)
    tr_nz = tr_y != 0
    tr_yb_raw = (tr_y > 0).float()
    if use_pos_weight:
        n_pos = float(tr_yb_raw[tr_nz].sum().item())
        n_neg = float((1.0 - tr_yb_raw[tr_nz]).sum().item())
        pw_val = n_neg / max(n_pos, 1.0)
    else:
        pw_val = 1.0
    pos_w = torch.tensor(pw_val, device=device)

    tr_yb = tr_yb_raw * (1.0 - label_smooth) + 0.5 * label_smooth
    y_std = float(tr_y.std().item()) + 1e-6
    tr_y_aux = torch.clamp(tr_y / y_std, -3.0, 3.0)
    va_nz = va_y != 0
    va_yb = (va_y > 0).float()

    tf_dims = {tf: tr_tf[tf].shape[1] for tf in tfs}
    if arch == "film":
        model = KronosMTFv3GatedFiLM(tf_dims, n_tab=n_tab, proj_dim=proj_dim, tab_dim=tab_dim, dropout=dropout, noise_std=noise_std).to(device)
    elif arch == "corr_xattn":
        model = KronosMTFv3CorrTransformer(tf_dims, n_tab=n_tab, d_model=d_model, n_heads=4, dropout=dropout, noise_std=noise_std).to(device)
    else:
        raise ValueError(arch)

    n_params = count_trainable(model)
    # FIX #1: Proper AdamW param groups (wd=0.0 on bias, norms, embeddings, scalars!)
    param_groups = build_adamw_param_groups(model, weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr)
    # FIX #3: Linear LR warmup -> Cosine annealing!
    wu = max(1, min(warmup_epochs, epochs - 1)) if epochs > 1 else 0
    if wu > 0:
        sched_wu = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=wu)
        sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - wu), eta_min=lr * 0.05)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [sched_wu, sched_cos], milestones=[wu])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)

    # FIX #2: Proper EMA decay (0.995) with step-based ramp-up!
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    step = 0
    best_score = float("inf")
    best_state = copy.deepcopy(ema_state)
    best_ep = 0
    no_imp = 0
    gen = torch.Generator(device=device).manual_seed(seed)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen, device=device)
        for s in range(0, n_tr, batch_size):
            ib = perm[s : s + batch_size]
            tf_b = {tf: tr_tf[tf][ib] for tf in tfs}
            tab_b = tr_tab[ib] if tr_tab is not None else None
            aid_b = tr_aid[ib]
            yb_b = tr_yb[ib]
            ya_b = tr_y_aux[ib]
            nz_b = tr_nz[ib].float()

            optimizer.zero_grad(set_to_none=True)
            out = model(tf_b, tab_b, aid_b)
            bce = F.binary_cross_entropy_with_logits(out["logit"], yb_b, pos_weight=pos_w, reduction="none")
            loss = (bce * nz_b).sum() / nz_b.sum().clamp_min(1.0)
            if aux_ret_w > 0.0:
                loss = loss + aux_ret_w * F.huber_loss(out["ret_pred"], ya_b, delta=1.0)
            if "branch_logits" in out:
                bl = out["branch_logits"]
                bl_l = F.binary_cross_entropy_with_logits(bl, yb_b.unsqueeze(1).expand_as(bl), pos_weight=pos_w, reduction="none").mean(dim=1)
                loss = loss + 0.15 * ((bl_l * nz_b).sum() / nz_b.sum().clamp_min(1.0))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            step += 1
            d_eff = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for k_s, v_s in model.state_dict().items():
                    if v_s.is_floating_point():
                        ema_state[k_s].mul_(d_eff).add_(v_s, alpha=1.0 - d_eff)
                    else:
                        ema_state[k_s].copy_(v_s)
        scheduler.step()

        if patience < 999:
            backup = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_state)
            model.eval()
            with torch.no_grad():
                ov = model(va_tf, va_tab, va_aid)
                va_l = float(F.binary_cross_entropy_with_logits(ov["logit"][va_nz], va_yb[va_nz]).item())
            model.load_state_dict(backup)
            if va_l < best_score - 1e-6:
                best_score = va_l
                best_state = copy.deepcopy(ema_state)
                best_ep = ep
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break
        else:
            best_state = ema_state
            best_ep = ep

    model.load_state_dict(best_state)
    model.eval()

    target_idx = eval_indices if eval_indices is not None else va_i
    ev_tf, ev_tab, ev_aid, _ = _pack(target_idx)
    with torch.no_grad():
        out_ev = model(ev_tf, ev_tab, ev_aid)
        probs = torch.sigmoid(out_ev["logit"]).cpu().numpy()
        w_ev = out_ev["weights"].cpu().numpy() if "weights" in out_ev else None

    nv = len(target_idx)
    preds = {s: probs[i * nv : (i + 1) * nv] for i, s in enumerate(syms)}
    payload = {
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "best_ep": best_ep,
        "backbone": data["backbone"],
        "arch": arch,
        "tfs": list(tfs),
        "tf_dims": tf_dims,
        "n_tab": n_tab,
        "use_tab": use_tab,
        "use_s1": use_s1,
        "use_greedy": use_greedy,
        "use_raw_corr": use_raw_corr,
        "proj_dim": proj_dim,
        "tab_dim": tab_dim,
        "d_model": d_model,
        "pos_weight_used": pw_val,
        "tf_sc": tf_sc,
        "t_mu": t_mu,
        "t_sd": t_sd,
        "weights_mean": {s: w_ev[i * nv : (i + 1) * nv].mean(axis=0).tolist() for i, s in enumerate(syms)} if w_ev is not None else {},
    }
    return preds, payload, n_params


def run_cv_spec(data: dict[str, Any], folds, name: str, seeds=(42, 123, 2026), device="cuda", **kw) -> dict[str, Any]:
    t0 = time.perf_counter()
    fms, eps, n_p = [], [], 0
    corr_scales = []
    for tr_i, va_i, fname in folds:
        acc = {s: [] for s in SYMBOLS}
        for sd in seeds:
            pr, pl, n_p = train_v3_fold(data, tr_i, va_i, seed=sd, device=device, **kw)
            eps.append(pl["best_ep"])
            if "corr_bias_scale" in pl["state_dict"]:
                corr_scales.append(pl["state_dict"]["corr_bias_scale"].abs().mean().item())
            for s in SYMBOLS:
                acc[s].append(pr[s])
        for s in SYMBOLS:
            sd_d = data["symbols"][s]
            fms.append({"fold": fname, "symbol": s, **eval_probs(sd_d["y"][va_i], np.mean(acc[s], axis=0), sd_d["y_lag5m"][va_i])})
    df_f = pd.DataFrame(fms)
    f4 = df_f[df_f["fold"] == "F4_exact_val"]
    rec = {
        "name": name, "backbone": data["backbone"], "trainable_params": n_p,
        "avg_best_ep": float(np.mean(eps)), "ep_std": float(np.std(eps)),
        "mean_abs_corr_bias": float(np.mean(corr_scales)) if corr_scales else None,
        "cv_da_mean": float(df_f["da"].mean()), "cv_da_btc": float(df_f[df_f["symbol"]=="BTCUSDT"]["da"].mean()),
        "cv_da_eth": float(df_f[df_f["symbol"]=="ETHUSDT"]["da"].mean()), "cv_ic_mean": float(df_f["ic"].mean()),
        "cv_auc_mean": float(df_f["auc"].mean()), "cv_da_lag5m_mean": float(df_f["da_lag5m"].mean()),
        "cv_ic_lag5m_mean": float(df_f["ic_lag5m"].mean()), "f4_da_mean": float(f4["da"].mean()),
        "pred_up_mean": float(df_f["pred_up_pct"].mean()), "elapsed_sec": round(time.perf_counter() - t0, 1),
        "folds": fms,
    }
    cb_str = f" |corrB|={rec['mean_abs_corr_bias']:.3f}" if rec["mean_abs_corr_bias"] is not None else ""
    print(f"  {name:34s} | params={n_p:>7,} | CV_DA={rec['cv_da_mean']:5.2f}% (B:{rec['cv_da_btc']:5.2f} E:{rec['cv_da_eth']:5.2f}) | IC={rec['cv_ic_mean']:+.4f} AUC={rec['cv_auc_mean']:.4f} | lag5={rec['cv_da_lag5m_mean']:5.2f}% | F4={rec['f4_da_mean']:5.2f}% | UP%={rec['pred_up_mean']:4.1f}% | ep={rec['avg_best_ep']:4.1f}±{rec['ep_std']:.1f}{cb_str} ({rec['elapsed_sec']:.0f}s)")
    return rec


def main_cv() -> None:
    OUT_V3.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== V3 WALK-FORWARD CV (STRICTLY PRE-TEST, ZERO TEST PEEKING) | device={device} ===")
    all_res = []

    print("\n--- 1. KRONOS-SMALL (24.7M, d=512) WITH ALL V3 BUG FIXES ---")
    ds = load_v3_bundle("small", include_test=False)
    folds = make_expanding_folds(len(ds["symbols"]["BTCUSDT"]["y"]), n_val_fixed=3247, purge=4)
    all_res.append(run_cv_spec(ds, folds, "V3_S_film_7TF_kronos_only", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=False, use_raw_corr=False, lr=6e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2))
    all_res.append(run_cv_spec(ds, folds, "V3_S_film_7TF_kronos_greedy", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=True, use_raw_corr=False, lr=6e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2))
    all_res.append(run_cv_spec(ds, folds, "V3_S_film_514_full", arch="film", tfs=("5m","15m","30m","1h","4h"), use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=6e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, proj_dim=48, tab_dim=48, warmup_epochs=2))
    all_res.append(run_cv_spec(ds, folds, "V3_S_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, d_model=64, warmup_epochs=2))
    all_res.append(run_cv_spec(ds, folds, "V3_S_corr_xattn_7TF_kronos", arch="corr_xattn", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, d_model=64, warmup_epochs=2))
    del ds

    if (CACHE_BASE / "BTCUSDT" / "emb_5m_last.npy").exists():
        print("\n--- 2. KRONOS-BASE (102.3M, d=832, LARGEST OPEN-SOURCE!) WITH ALL V3 BUG FIXES ---")
        db = load_v3_bundle("base", include_test=False)
        for nm, tfs, c in [("V3_B_logreg_5m_bal", ("5m",), 1e-4), ("V3_B_logreg_7TF_bal", ALL_7_TFS, 5e-5)]:
            r = gpu_logreg_balanced_cv(db, folds, nm, tfs, c_val=c, balanced=True)
            all_res.append(r)
            print(f"  {r['name']:34s} | params={r['trainable_params']:>7,} | CV_DA={r['cv_da_mean']:5.2f}% (B:{r['cv_da_btc']:5.2f} E:{r['cv_da_eth']:5.2f}) | IC={r['cv_ic_mean']:+.4f} AUC={r['cv_auc_mean']:.4f} | lag5={r['cv_da_lag5m_mean']:5.2f}% | F4={r['f4_da_mean']:5.2f}% | UP%={r['pred_up_mean']:4.1f}%")
        all_res.append(run_cv_spec(db, folds, "V3_B_film_7TF_kronos_only", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=False, use_raw_corr=False, lr=5e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2))
        all_res.append(run_cv_spec(db, folds, "V3_B_film_7TF_kronos_greedy", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2))
        all_res.append(run_cv_spec(db, folds, "V3_B_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=4e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, d_model=64, warmup_epochs=2))
        all_res.append(run_cv_spec(db, folds, "V3_B_film_514_full", arch="film", tfs=("5m","15m","30m","1h","4h"), use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, proj_dim=48, tab_dim=48, warmup_epochs=2))
        del db

    ranked = sorted(all_res, key=lambda d: d["cv_da_mean"], reverse=True)
    print("\n=== V3 PRE-TEST WALK-FORWARD CV LEADERBOARD ===")
    for r in ranked:
        print(f"  {r['name']:34s} | CV_DA={r['cv_da_mean']:5.2f}% | IC={r['cv_ic_mean']:+.4f} | AUC={r['cv_auc_mean']:.4f} | lag5={r['cv_da_lag5m_mean']:5.2f}% | F4={r['f4_da_mean']:5.2f}% | UP%={r['pred_up_mean']:4.1f}%")

    with open(OUT_V3 / "cv_results_v3.json", "w", encoding="utf-8") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved {OUT_V3 / 'cv_results_v3.json'}")


def main_final() -> None:
    OUT_V3.mkdir(parents=True, exist_ok=True)
    pred_dir = OUT_V3 / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    CKPT_V3.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    cv_d = {r["name"]: r for r in json.load(open(OUT_V3 / "cv_results_v3.json", encoding="utf-8"))}
    print(f"=== V3 LOCKED FINAL TEST EVALUATION (ZERO POST-CV TUNING) | device={device} ===")

    # Exact specs matching CV (use CV avg_best_ep rounded for clean refit, AND train-only early-stop!)
    ds = load_v3_bundle("small", include_test=True)
    db = load_v3_bundle("base", include_test=True)
    sp = ds["symbols"]["BTCUSDT"]["split"]
    tr_i = np.where(sp == "train")[0]
    va_i = np.where(sp == "val")[0]
    trva_i = np.where((sp == "train") | (sp == "val"))[0]
    te_i = np.where(sp == "test")[0]

    preds_te: dict[str, dict[str, np.ndarray]] = {}
    params_map: dict[str, int] = {}

    def _run_final_torch(tag: str, bundle, refit: bool, **kw):
        ep_cv = max(3, int(round(cv_d[kw.pop("cv_key")]["avg_best_ep"]))) if refit else kw.pop("cv_key") and 30
        pat = 9999 if refit else 9
        fit_i = trva_i if refit else tr_i
        val_i_use = te_i if refit else va_i
        acc = {s: [] for s in SYMBOLS}
        n_p = 0
        eps = []
        cb_vals = []
        ss_vals = []
        for sd in SEEDS_5:
            pr, pl, n_p = train_v3_fold(bundle, fit_i, val_i_use, seed=sd, device=device, epochs=ep_cv, patience=pat, eval_indices=te_i, **kw)
            eps.append(pl["best_ep"])
            if "corr_bias_scale" in pl["state_dict"]:
                cb_vals.append(pl["state_dict"]["corr_bias_scale"].abs().mean().item())
            if "skip_scale" in pl["state_dict"]:
                ss_vals.append(float(torch.sigmoid(pl["state_dict"]["skip_scale"]).item()))
            if sd == 42:
                torch.save(pl, CKPT_V3 / f"{tag}_seed42.pt")
            for s in SYMBOLS:
                acc[s].append(pr[s])
        preds_te[tag] = {s: np.mean(acc[s], axis=0) for s in SYMBOLS}
        params_map[tag] = n_p
        for s in SYMBOLS:
            df_t = bundle["symbols"][s]["df"].iloc[te_i][["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret", "target_log_ret_lag5m"]].copy()
            df_t["prob_up"] = preds_te[tag][s]
            df_t["pred_up"] = (preds_te[tag][s] >= 0.5).astype(int)
            df_t.to_csv(pred_dir / f"{s}_{tag}_test.csv", index=False)
        cb_s = f" |corrB|={np.mean(cb_vals):.3f}" if cb_vals else ""
        ss_s = f" sig(skip)={np.mean(ss_vals):.3f}" if ss_vals else ""
        print(f"  Trained {tag:34s} | params={n_p:>7,} | eps={eps}{cb_s}{ss_s}")

    # Run balanced Kronos-base 5m & 7TF logistic baselines on train+val -> test!
    for tag, tfs, c in [("V3_B_logreg_5m_refit", ("5m",), 1e-4), ("V3_B_logreg_7TF_refit", ALL_7_TFS, 5e-5)]:
        Xb = np.concatenate([db["symbols"]["BTCUSDT"]["embs"][tf] for tf in tfs], axis=1)
        Xe = np.concatenate([db["symbols"]["ETHUSDT"]["embs"][tf] for tf in tfs], axis=1)
        Xtr_r = np.concatenate([Xb[trva_i], Xe[trva_i]], axis=0)
        ytr_r = np.concatenate([db["symbols"]["BTCUSDT"]["y"][trva_i], db["symbols"]["ETHUSDT"]["y"][trva_i]], axis=0)
        sc = StandardScaler().fit(Xtr_r)
        Xt = torch.from_numpy(np.clip(sc.transform(Xtr_r), -6.0, 6.0).astype(np.float32)).to(device)
        yb = (ytr_r > 0).astype(np.float32)
        yt = torch.from_numpy(yb).to(device)
        pw = torch.tensor(float((1.0 - yb).sum() / max(yb.sum(), 1.0)), device=device)
        w_p = torch.zeros(Xt.shape[1], device=device, requires_grad=True)
        b_p = torch.zeros(1, device=device, requires_grad=True)
        opt = torch.optim.LBFGS([w_p, b_p], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
        l2_c = float(1.0 / c)
        def _cl():
            opt.zero_grad()
            loss = (F.binary_cross_entropy_with_logits(Xt @ w_p + b_p, yt, pos_weight=pw, reduction="sum") + 0.5 * l2_c * (w_p * w_p).sum()) / len(Xt)
            loss.backward()
            return loss
        opt.step(_cl)
        preds_te[tag] = {}
        params_map[tag] = Xt.shape[1] + 1
        with torch.no_grad():
            for s, Xall in [("BTCUSDT", Xb), ("ETHUSDT", Xe)]:
                pt = torch.sigmoid(torch.from_numpy(np.clip(sc.transform(Xall[te_i]), -6.0, 6.0).astype(np.float32)).to(device) @ w_p + b_p).cpu().numpy()
                preds_te[tag][s] = pt
                df_t = db["symbols"][s]["df"].iloc[te_i][["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret", "target_log_ret_lag5m"]].copy()
                df_t["prob_up"] = pt; df_t["pred_up"] = (pt >= 0.5).astype(int)
                df_t.to_csv(pred_dir / f"{s}_{tag}_test.csv", index=False)

    # Kronos-small V3 (apples-to-apples vs V2!)
    _run_final_torch("V3_S_film_7TF_kronos_refit", ds, True, cv_key="V3_S_film_7TF_kronos_only", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=False, use_raw_corr=False, lr=6e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2)
    _run_final_torch("V3_S_film_7TF_greedy_refit", ds, True, cv_key="V3_S_film_7TF_kronos_greedy", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=True, use_raw_corr=False, lr=6e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2)
    _run_final_torch("V3_S_corr_xattn_7TF_full", ds, False, cv_key="V3_S_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, d_model=64, warmup_epochs=2)
    _run_final_torch("V3_S_corr_xattn_7TF_full_refit", ds, True, cv_key="V3_S_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, d_model=64, warmup_epochs=2)
    _run_final_torch("V3_S_film_514_full_refit", ds, True, cv_key="V3_S_film_514_full", arch="film", tfs=("5m","15m","30m","1h","4h"), use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=6e-4, weight_decay=0.4, ema_decay=0.995, use_pos_weight=True, proj_dim=48, tab_dim=48, warmup_epochs=2)

    # Kronos-base V3 (102.3M largest open-source!)
    _run_final_torch("V3_B_film_7TF_kronos_refit", db, True, cv_key="V3_B_film_7TF_kronos_only", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=False, use_raw_corr=False, lr=5e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2)
    _run_final_torch("V3_B_film_7TF_greedy_refit", db, True, cv_key="V3_B_film_7TF_kronos_greedy", arch="film", tfs=ALL_7_TFS, use_tab=False, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, proj_dim=48, warmup_epochs=2)
    _run_final_torch("V3_B_film_514_full_refit", db, True, cv_key="V3_B_film_514_full", arch="film", tfs=("5m","15m","30m","1h","4h"), use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=5e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, proj_dim=48, tab_dim=48, warmup_epochs=2)
    _run_final_torch("V3_B_corr_xattn_7TF_full_refit", db, True, cv_key="V3_B_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, use_tab=True, use_s1=True, use_greedy=True, use_raw_corr=False, lr=4e-4, weight_decay=0.5, ema_decay=0.995, use_pos_weight=True, d_model=64, warmup_epochs=2)

    # Clean equal-weight ensembles (frozen pre-test — zero weight tuning!)
    def _ens(tag: str, members: list[str]):
        preds_te[tag] = {s: np.mean([preds_te[m][s] for m in members], axis=0) for s in SYMBOLS}
        for s in SYMBOLS:
            df_t = ds["symbols"][s]["df"].iloc[te_i][["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret", "target_log_ret_lag5m"]].copy()
            df_t["prob_up"] = preds_te[tag][s]; df_t["pred_up"] = (preds_te[tag][s] >= 0.5).astype(int)
            df_t.to_csv(pred_dir / f"{s}_{tag}_test.csv", index=False)

    _ens("V3_ENS_small_kronos", ["V3_S_film_7TF_kronos_refit", "V3_S_film_7TF_greedy_refit"])
    _ens("V3_ENS_base_kronos", ["V3_B_logreg_5m_refit", "V3_B_film_7TF_kronos_refit", "V3_B_film_7TF_greedy_refit"])
    _ens("V3_ENS_small_plus_base", ["V3_S_film_7TF_kronos_refit", "V3_S_corr_xattn_7TF_full_refit", "V3_B_film_7TF_kronos_refit", "V3_B_corr_xattn_7TF_full_refit"])
    _ens("V3_ENS_all_top", ["V3_S_film_7TF_kronos_refit", "V3_S_corr_xattn_7TF_full_refit", "V3_B_logreg_5m_refit", "V3_B_film_7TF_kronos_refit", "V3_B_corr_xattn_7TF_full_refit"])

    # Score against E1, E2, v1 E5, and V2 champions!
    e1 = {s: pd.read_csv(RES_V1 / "predictions" / f"{s}_E1_original_kronos_seed42_test.csv")["pred_log_ret"].to_numpy() for s in SYMBOLS}
    e2 = {s: pd.read_csv(RES_V1 / "predictions" / f"{s}_E2_corrected_kronos_seed42_test.csv")["pred_log_ret"].to_numpy() for s in SYMBOLS}
    e5 = {s: pd.read_csv(RES_V1 / "predictions" / f"{s}_E5_mtf_adaptive_seed42_test.csv")["pred_log_ret"].to_numpy() for s in SYMBOLS}
    y_all = np.concatenate([ds["symbols"][s]["y"][te_i] for s in SYMBOLS])
    nz_all = y_all != 0
    yt_all = (y_all[nz_all] > 0).astype(int)
    e1_all = np.concatenate([e1[s] for s in SYMBOLS])
    e5_all = np.concatenate([e5[s] for s in SYMBOLS])

    print("\n================ V3 UNTOUCHED TEST SET RESULTS (BTC + ETH = 6,492 moving hours) ================")
    out_j: dict[str, Any] = {}
    for tag, pd_s in preds_te.items():
        syms_out = {}
        das, das5, ics, aucs = [], [], [], []
        for s in SYMBOLS:
            y = ds["symbols"][s]["y"][te_i]
            y5 = ds["symbols"][s]["y_lag5m"][te_i]
            p = pd_s[s]
            m = eval_probs(y, p, y5)
            nz = y != 0
            right = int(((p[nz] >= 0.5) == (y[nz] > 0)).sum())
            das.append(m["da"]); das5.append(m["da_lag5m"]); ics.append(m["ic"]); aucs.append(m["auc"])
            syms_out[s] = {**m, "right": right, "n_nz": int(nz.sum())}
        p_all = np.concatenate([pd_s[s] for s in SYMBOLS])
        pool_r = int(((p_all[nz_all] >= 0.5) == (yt_all == 1)).sum())
        pool_da = 100.0 * pool_r / int(nz_all.sum())
        pool_auc = float(roc_auc_score(yt_all, p_all[nz_all]))
        pool_ic = float(stats.spearmanr(p_all[nz_all], y_all[nz_all]).statistic)
        mc1 = mcnemar_test(y_all, p_all >= 0.5, e1_all > 0)
        mc5 = mcnemar_test(y_all, p_all >= 0.5, e5_all > 0)
        p50 = float(stats.binomtest(pool_r, int(nz_all.sum()), 0.5).pvalue)
        pdn = float(stats.binomtest(pool_r, int(nz_all.sum()), float((y_all[nz_all] < 0).mean())).pvalue)
        # Top 10% & 20% confidence calibration
        dist = np.abs(p_all - 0.5)
        m20 = (dist >= np.quantile(dist, 0.80)) & nz_all
        m10 = (dist >= np.quantile(dist, 0.90)) & nz_all
        da20 = float(100.0 * ((p_all[m20] >= 0.5) == (y_all[m20] > 0)).mean())
        da10 = float(100.0 * ((p_all[m10] >= 0.5) == (y_all[m10] > 0)).mean())
        bp20 = float(np.mean(np.where(p_all[m20] >= 0.5, 1.0, -1.0) * y_all[m20]) * 1e4)
        bp10 = float(np.mean(np.where(p_all[m10] >= 0.5, 1.0, -1.0) * y_all[m10]) * 1e4)

        out_j[tag] = {
            "trainable_params": params_map.get(tag, 0),
            "avg_da": pool_da, "right_total": pool_r, "n_total": int(nz_all.sum()),
            "avg_da_lag5m": float(np.mean(das5)), "pool_auc": pool_auc, "pool_ic": pool_ic,
            "p_vs_50": p50, "p_vs_always_down": pdn,
            "mcnemar_vs_E1": mc1, "mcnemar_vs_v1_E5": mc5,
            "top20_da": da20, "top20_bps": bp20, "top10_da": da10, "top10_bps": bp10,
            "symbols": syms_out,
        }
        print(
            f"  {tag:32s} | AVG={pool_da:5.2f}% ({pool_r}/{int(nz_all.sum())}) "
            f"| BTC={syms_out['BTCUSDT']['da']:5.2f}%(UP{syms_out['BTCUSDT']['pred_up_pct']:4.1f}%) "
            f"ETH={syms_out['ETHUSDT']['da']:5.2f}%(UP{syms_out['ETHUSDT']['pred_up_pct']:4.1f}%) "
            f"| lag5={np.mean(das5):5.2f}% | AUC={pool_auc:.4f} IC={pool_ic:+.4f} "
            f"| t20={da20:4.1f}%({bp20:+.1f}b) t10={da10:4.1f}%({bp10:+.1f}b) "
            f"| vsE1:{mc1['net_gain_hrs']:+4d}(p={mc1['p_value']:.2g}) vsE5:{mc5['net_gain_hrs']:+4d}(p={mc5['p_value']:.2g})"
        )

    with open(OUT_V3 / "final_test_results_v3.json", "w", encoding="utf-8") as f:
        json.dump(out_j, f, indent=2)
    print(f"\nSaved {OUT_V3 / 'final_test_results_v3.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["cv", "final"], required=True)
    args = parser.parse_args()
    if args.phase == "cv":
        main_cv()
    else:
        main_final()


if __name__ == "__main__":
    main()
