"""Kronos-MTF v2 Walk-Forward CV & Final Locked Evaluation Pipeline.

Strictly enforces ZERO test-set peeking during `--phase cv`:
- Loads only `split != 'test'` (`2024-07-01` -> `2026-08-06`, 18,400 hours/asset).
- Uses 4 expanding-window purged chronological folds (Fold 4 = exact v1 `val` split!).
- Isolates every single change: loss fix, 15m/30m/4h expansion, pooling, order-flow &
  cross-TF correlation features, joint BTC+ETH training, magnitude-weighted BCE, EMA,
  FiLM regime conditioning, Correlation-Biased Transformer, and hybrid ensemble.

Only `--phase final` touches the locked `test` split (`2026-08-06` -> `2026-12-19`, 3,248 hrs/asset).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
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
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.decomposition import TruncatedSVD  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import log_loss, roc_auc_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from architectures.kronos_mtf_v2 import (  # noqa: E402
    KronosMTFv2CorrTransformer,
    KronosMTFv2GatedFiLM,
    KronosMTFv2LinearSkip,
    count_trainable,
)

DATA_DIR = Path(r"D:\kronons ann\research\data\processed")
CACHE_DIR = Path(r"D:\kronons ann\research\cache\features")
META_DIR = Path(r"D:\kronons ann\research\data\metadata")
OUT_DIR = Path(r"D:\kronons ann\research\results\v2")
CKPT_DIR = Path(r"D:\kronons ann\research\models\checkpoints_v2")

SYMBOLS = ("BTCUSDT", "ETHUSDT")
OLD_TFS = ("5m", "1h", "2h", "1d")
ALL_7_TFS = ("5m", "15m", "30m", "1h", "2h", "4h", "1d")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_v2_bundle(include_test: bool = False) -> dict[str, Any]:
    meta = json.load(open(META_DIR / "v2_dataset_meta.json", encoding="utf-8"))
    feat_cols = meta["BTCUSDT"]["v2_feature_cols"]
    data: dict[str, Any] = {"feat_cols": feat_cols, "symbols": {}}
    for sym in SYMBOLS:
        df = pd.read_parquet(DATA_DIR / f"{sym}_mtf_v2_index.parquet")
        mask = np.ones(len(df), dtype=bool) if include_test else (df["split"].to_numpy() != "test")
        sub = df.loc[mask].reset_index(drop=True)
        row_idx = np.where(mask)[0]

        embs: dict[str, np.ndarray] = {}
        for tf in ALL_7_TFS:
            for pool in ("last", "mean"):
                p = CACHE_DIR / sym / f"emb_{tf}_{pool}.npy"
                if p.exists():
                    embs[f"{tf}_{pool}"] = np.load(p)[row_idx].astype(np.float32)
            p4 = CACHE_DIR / sym / f"emb_{tf}_last4.npy"
            if p4.exists():
                embs[f"{tf}_last4"] = np.load(p4)[row_idx].astype(np.float32)

        # s1 logit diagnostics (uncertainty / confidence features from frozen Kronos!)
        s1_parts = []
        s1_names = []
        for tf in ("5m", "15m", "30m", "1h", "4h"):
            sp = CACHE_DIR / sym / f"s1stats_{tf}.npy"
            if sp.exists():
                s1_parts.append(np.load(sp)[row_idx].astype(np.float32))
                for nm in ("ent", "top1", "top5", "lgstd"):
                    s1_names.append(f"s1_{tf}_{nm}")
        s1_mat = np.concatenate(s1_parts, axis=1) if s1_parts else np.zeros((len(sub), 0), dtype=np.float32)

        data["symbols"][sym] = {
            "df": sub,
            "embs": embs,
            "tab": sub[feat_cols].to_numpy(dtype=np.float32),
            "s1": s1_mat,
            "s1_names": s1_names,
            "y": sub["target_log_ret"].to_numpy(dtype=np.float64),
            "y_lag5m": sub["target_log_ret_lag5m"].to_numpy(dtype=np.float64),
            "y_4h": sub["target_log_ret_4h"].to_numpy(dtype=np.float64),
            "split": sub["split"].to_numpy(),
            "time": sub["forecast_time_utc"].to_numpy(),
            "close_t": sub["close_t"].to_numpy(dtype=np.float64),
        }
    return data


def make_expanding_folds(n_pretest: int, n_val_fixed: int = 3247, purge: int = 4) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """4 expanding purged chronological folds strictly inside pre-test (train+val).

    Fold 4 matches the exact v1 validation split (last 3,247 pre-test rows).
    """
    folds = []
    # Pre-test = 18,400 rows; val_fixed = 3,247 -> train = 15,153
    # Splits of size ~2,500–3,247:
    #   F1: [0 : 7500]    -> val [7504 : 10050]
    #   F2: [0 : 10050]   -> val [10054 : 12600]
    #   F3: [0 : 12600]   -> val [12604 : 15150]
    #   F4: [0 : 15153]   -> val [15153 : 18400] (exact v1 val, already purged by target_time <= boundary!)
    train_end_f4 = n_pretest - n_val_fixed
    specs = [
        (7500, 10050, "F1_2025H2"),
        (10050, 12600, "F2_2025Q4"),
        (12600, train_end_f4 - 1, "F3_2026Q1"),
    ]
    for tr_end, va_end, name in specs:
        tr = np.arange(0, tr_end - purge)
        va = np.arange(tr_end, va_end)
        folds.append((tr, va, name))
    folds.append((np.arange(0, train_end_f4), np.arange(train_end_f4, n_pretest), "F4_exact_val"))
    return folds


def eval_probs(y_ret: np.ndarray, p_up: np.ndarray, y_lag5m: np.ndarray | None = None, thr: float = 0.5) -> dict[str, float]:
    nz = y_ret != 0
    yt = (y_ret[nz] > 0).astype(int)
    pr = p_up[nz]
    pred_up = (pr >= thr).astype(int)
    da = float(np.mean(pred_up == yt) * 100.0)
    up_pct = float(np.mean(pred_up == 1) * 100.0)
    ic = float(stats.spearmanr(pr, y_ret[nz]).statistic) if np.std(pr) > 1e-12 else 0.0
    try:
        auc = float(roc_auc_score(yt, pr))
    except Exception:
        auc = 0.5
    pr_clip = np.clip(pr, 1e-6, 1.0 - 1e-6)
    ll = float(log_loss(yt, pr_clip, labels=[0, 1]))
    rec_up = float(np.mean(pred_up[yt == 1] == 1)) if (yt == 1).any() else 0.0
    rec_dn = float(np.mean(pred_up[yt == 0] == 0)) if (yt == 0).any() else 0.0
    bal = 0.5 * (rec_up + rec_dn) * 100.0
    # Simple gross 0bps sign return
    pos = np.where(pr >= thr, 1.0, -1.0)
    sr = np.expm1(y_ret[nz])
    g_ret = float((np.prod(1.0 + pos * sr) - 1.0) * 100.0)
    out = {
        "da": da,
        "bal_acc": bal,
        "ic": ic,
        "auc": auc,
        "logloss": ll,
        "pred_up_pct": up_pct,
        "gross_0bps_pct": g_ret,
    }
    if y_lag5m is not None:
        m5 = np.isfinite(y_lag5m) & (y_lag5m != 0)
        if m5.sum() > 50:
            out["da_lag5m"] = float(np.mean((p_up[m5] >= thr) == (y_lag5m[m5] > 0)) * 100.0)
            out["ic_lag5m"] = float(stats.spearmanr(p_up[m5], y_lag5m[m5]).statistic) if np.std(p_up[m5]) > 1e-12 else 0.0
    return out


def build_tf_dict_np(sym_data: dict[str, Any], tfs: tuple[str, ...], pool_mode: str = "last") -> dict[str, np.ndarray]:
    out = {}
    for tf in tfs:
        if pool_mode == "last":
            out[tf] = sym_data["embs"][f"{tf}_last"]
        elif pool_mode == "last_mean":
            out[tf] = np.concatenate([sym_data["embs"][f"{tf}_last"], sym_data["embs"][f"{tf}_mean"]], axis=1)
        elif pool_mode == "last_diff":
            l_v = sym_data["embs"][f"{tf}_last"]
            m_v = sym_data["embs"][f"{tf}_mean"]
            out[tf] = np.concatenate([l_v, l_v - m_v], axis=1)
        elif pool_mode == "last4":
            key = f"{tf}_last4" if f"{tf}_last4" in sym_data["embs"] else f"{tf}_last"
            out[tf] = sym_data["embs"][key]
        else:
            raise ValueError(pool_mode)
    return out


def build_corr_features_np(sym_data: dict[str, Any], tfs: tuple[str, ...]) -> np.ndarray:
    """Explicit raw Kronos cross-timeframe embedding cosine similarities & norm ratios."""
    if len(tfs) < 2:
        return np.zeros((len(sym_data["y"]), 0), dtype=np.float32)
    vecs = []
    norms = []
    for tf in tfs:
        v = sym_data["embs"][f"{tf}_last"].astype(np.float32)
        nrm = np.linalg.norm(v, axis=1, keepdims=True)
        vecs.append(v / np.maximum(nrm, 1e-8))
        norms.append(nrm)
    feats = []
    for i in range(len(tfs)):
        for j in range(i + 1, len(tfs)):
            feats.append(np.sum(vecs[i] * vecs[j], axis=1, keepdims=True))
    # Also log ratio of norms between adjacent timeframes
    for i in range(len(tfs) - 1):
        feats.append(np.log(np.maximum(norms[i], 1e-6) / np.maximum(norms[i + 1], 1e-6)))
    return np.concatenate(feats, axis=1).astype(np.float32)


def run_sklearn_cv(
    data: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray, str]],
    name: str,
    tfs: tuple[str, ...],
    pool_mode: str = "last",
    use_kronos: bool = True,
    use_tab: bool = False,
    use_s1: bool = False,
    use_emb_corr: bool = False,
    model_type: str = "logreg",
    c_val: float = 1e-4,
    joint_assets: bool = False,
    use_mag_weight: bool = False,
    svd_dim: int = 32,
) -> dict[str, Any]:
    """Fast deterministic walk-forward CV for linear / GBDT baselines & probes."""
    oof_preds: dict[str, dict[str, np.ndarray]] = {s: {} for s in SYMBOLS}
    fold_metrics = []

    for tr_i, va_i, fname in folds:
        def _build_X(sym: str) -> np.ndarray:
            sd = data["symbols"][sym]
            parts = []
            if use_kronos:
                td = build_tf_dict_np(sd, tfs, pool_mode)
                parts.extend([td[tf] for tf in tfs])
            if use_emb_corr:
                parts.append(build_corr_features_np(sd, tfs))
            if use_tab:
                parts.append(sd["tab"])
            if use_s1:
                parts.append(sd["s1"])
            return np.concatenate(parts, axis=1).astype(np.float32)

        def _fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray) -> np.ndarray:
            sc = StandardScaler().fit(Xtr)
            Xtr_s = np.clip(sc.transform(Xtr), -6.0, 6.0)
            Xva_s = np.clip(sc.transform(Xva), -6.0, 6.0)
            yb = (ytr > 0).astype(int)
            # Sample weights: optionally emphasize bigger moves (capped so spikes don't dominate)
            if use_mag_weight:
                scale = np.median(np.abs(ytr)) + 1e-9
                sw = np.clip(np.abs(ytr) / scale, 0.25, 3.0)
            else:
                sw = None

            if model_type == "ridge":
                if Xtr_s.shape[1] > 300 and torch.cuda.is_available():
                    # Exact closed-form Ridge on GPU via dual/primal solve!
                    dev = "cuda"
                    Xt = torch.from_numpy(Xtr_s).to(dev)
                    yc = torch.from_numpy(np.clip(ytr, -0.02, 0.02).astype(np.float32)).to(dev)
                    if sw is not None:
                        swt = torch.from_numpy(sw.astype(np.float32)).to(dev).sqrt()
                        Xt_w = Xt * swt.unsqueeze(1)
                        mu_y = (yc * swt.square()).sum() / swt.square().sum()
                        yc_w = (yc - mu_y) * swt
                    else:
                        Xt_w = Xt
                        mu_y = yc.mean()
                        yc_w = yc - mu_y
                    lam = float(1.0 / max(c_val, 1e-9))
                    d_f = Xt_w.shape[1]
                    A = Xt_w.T @ Xt_w
                    A.diagonal().add_(lam)
                    b = Xt_w.T @ yc_w
                    w_hat = torch.linalg.solve(A, b)
                    p = (torch.from_numpy(Xva_s).to(dev) @ w_hat + mu_y).cpu().numpy()
                else:
                    reg = Ridge(alpha=1.0 / max(c_val, 1e-9))
                    reg.fit(Xtr_s, np.clip(ytr, -0.02, 0.02), sample_weight=sw)
                    p = reg.predict(Xva_s)
                return 1.0 / (1.0 + np.exp(-p * 500.0))
            if model_type == "logreg":
                if Xtr_s.shape[1] > 300 and torch.cuda.is_available():
                    # Exact convex L2 Logistic Regression on GPU via L-BFGS (identical objective to sklearn!)
                    dev = "cuda"
                    Xt = torch.from_numpy(Xtr_s).to(dev)
                    yt_t = torch.from_numpy(yb.astype(np.float32)).to(dev)
                    sw_t = torch.from_numpy(sw.astype(np.float32)).to(dev) if sw is not None else None
                    n_s, d_f = Xt.shape
                    w_p = torch.zeros(d_f, device=dev, requires_grad=True)
                    b_p = torch.zeros(1, device=dev, requires_grad=True)
                    l2_coef = float(1.0 / max(c_val, 1e-12))
                    opt = torch.optim.LBFGS([w_p, b_p], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")
                    def _closure():
                        opt.zero_grad()
                        lg = Xt @ w_p + b_p
                        bce = F.binary_cross_entropy_with_logits(lg, yt_t, reduction="none")
                        loss = (bce * sw_t).sum() if sw_t is not None else bce.sum()
                        loss = (loss + 0.5 * l2_coef * (w_p * w_p).sum()) / n_s
                        loss.backward()
                        return loss
                    opt.step(_closure)
                    with torch.no_grad():
                        p_va = torch.sigmoid(torch.from_numpy(Xva_s).to(dev) @ w_p + b_p).cpu().numpy()
                    return p_va
                clf = LogisticRegression(C=c_val, max_iter=400, solver="lbfgs")
                clf.fit(Xtr_s, yb, sample_weight=sw)
                return clf.predict_proba(Xva_s)[:, 1]
            if model_type == "hgb":
                # If high-dim Kronos embeddings included, PCA/SVD-compress on GPU strictly on train!
                if use_kronos and Xtr_s.shape[1] > 160:
                    k_end = Xtr_s.shape[1] - (data["symbols"]["BTCUSDT"]["tab"].shape[1] if use_tab else 0) - (data["symbols"]["BTCUSDT"]["s1"].shape[1] if use_s1 else 0) - (build_corr_features_np(data["symbols"]["BTCUSDT"], tfs).shape[1] if use_emb_corr else 0)
                    if torch.cuda.is_available():
                        Xt_k = torch.from_numpy(Xtr_s[:, :k_end]).to("cuda")
                        Xv_k = torch.from_numpy(Xva_s[:, :k_end]).to("cuda")
                        q_d = min(svd_dim, k_end - 1)
                        _, _, V = torch.pca_lowrank(Xt_k, q=q_d, center=False, niter=3)
                        Xtr_f = np.concatenate([(Xt_k @ V).cpu().numpy(), Xtr_s[:, k_end:]], axis=1)
                        Xva_f = np.concatenate([(Xv_k @ V).cpu().numpy(), Xva_s[:, k_end:]], axis=1)
                    else:
                        svd = TruncatedSVD(n_components=min(svd_dim, k_end - 1), random_state=42).fit(Xtr_s[:, :k_end])
                        Xtr_f = np.concatenate([svd.transform(Xtr_s[:, :k_end]), Xtr_s[:, k_end:]], axis=1)
                        Xva_f = np.concatenate([svd.transform(Xva_s[:, :k_end]), Xva_s[:, k_end:]], axis=1)
                else:
                    Xtr_f, Xva_f = Xtr_s, Xva_s
                clf = HistGradientBoostingClassifier(
                    max_iter=150, max_depth=3, learning_rate=0.03,
                    min_samples_leaf=200, l2_regularization=20.0, max_features=0.5,
                    early_stopping=True, validation_fraction=0.15, random_state=42,
                )
                clf.fit(Xtr_f, yb, sample_weight=sw)
                return clf.predict_proba(Xva_f)[:, 1]
            raise ValueError(model_type)

        if joint_assets:
            X_b = _build_X("BTCUSDT")
            X_e = _build_X("ETHUSDT")
            Xtr = np.concatenate([X_b[tr_i], X_e[tr_i]], axis=0)
            ytr = np.concatenate([data["symbols"]["BTCUSDT"]["y"][tr_i], data["symbols"]["ETHUSDT"]["y"][tr_i]], axis=0)
            Xva_all = np.concatenate([X_b[va_i], X_e[va_i]], axis=0)
            p_all = _fit_predict(Xtr, ytr, Xva_all)
            n_va = len(va_i)
            preds_sym = {"BTCUSDT": p_all[:n_va], "ETHUSDT": p_all[n_va:]}
        else:
            preds_sym = {}
            for sym in SYMBOLS:
                X = _build_X(sym)
                preds_sym[sym] = _fit_predict(X[tr_i], data["symbols"][sym]["y"][tr_i], X[va_i])

        for sym in SYMBOLS:
            sd = data["symbols"][sym]
            m = eval_probs(sd["y"][va_i], preds_sym[sym], sd["y_lag5m"][va_i])
            fold_metrics.append({"fold": fname, "symbol": sym, **m})
            oof_preds[sym][fname] = preds_sym[sym]

    df_fm = pd.DataFrame(fold_metrics)
    f4 = df_fm[df_fm["fold"] == "F4_exact_val"]
    summary = {
        "name": name,
        "cv_da_mean": float(df_fm["da"].mean()),
        "cv_da_btc": float(df_fm[df_fm["symbol"] == "BTCUSDT"]["da"].mean()),
        "cv_da_eth": float(df_fm[df_fm["symbol"] == "ETHUSDT"]["da"].mean()),
        "cv_ic_mean": float(df_fm["ic"].mean()),
        "cv_auc_mean": float(df_fm["auc"].mean()),
        "cv_da_lag5m_mean": float(df_fm["da_lag5m"].mean()),
        "cv_ic_lag5m_mean": float(df_fm["ic_lag5m"].mean()),
        "f4_da_mean": float(f4["da"].mean()),
        "f4_da_btc": float(f4[f4["symbol"] == "BTCUSDT"]["da"].iloc[0]),
        "f4_da_eth": float(f4[f4["symbol"] == "ETHUSDT"]["da"].iloc[0]),
        "f4_ic_mean": float(f4["ic"].mean()),
        "pred_up_mean": float(df_fm["pred_up_pct"].mean()),
        "folds": fold_metrics,
        "oof": {s: {k: v.tolist() for k, v in d.items()} for s, d in oof_preds.items()},
    }
    return summary


def train_torch_fold(
    data: dict[str, Any],
    tr_i: np.ndarray,
    va_i: np.ndarray,
    arch: str,
    tfs: tuple[str, ...],
    pool_mode: str,
    use_tab: bool,
    use_s1: bool,
    use_emb_corr: bool,
    joint_assets: bool,
    seed: int,
    device: str,
    lr: float = 1e-3,
    weight_decay: float = 0.2,
    epochs: int = 35,
    batch_size: int = 256,
    dropout: float = 0.55,
    noise_std: float = 0.08,
    label_smooth: float = 0.04,
    aux_ret_w: float = 0.10,
    use_mag_weight: bool = True,
    ema_decay: float = 0.92,
    proj_dim: int = 48,
    tab_dim: int = 48,
    d_model: int = 64,
    target_sym: str | None = None,
    patience: int = 10,
) -> tuple[dict[str, np.ndarray], dict[str, Any], int]:
    """Train one fold of a Kronos-MTF v2 PyTorch model on GPU with EMA + cosine LR + early stopping."""
    set_seed(seed)
    syms_tr = SYMBOLS if joint_assets else (target_sym,)

    # Build raw arrays
    tf_raw = {s: build_tf_dict_np(data["symbols"][s], tfs, pool_mode) for s in syms_tr}
    tab_raw = {}
    for s in syms_tr:
        parts = []
        if use_emb_corr:
            parts.append(build_corr_features_np(data["symbols"][s], tfs))
        if use_tab:
            parts.append(data["symbols"][s]["tab"])
        if use_s1:
            parts.append(data["symbols"][s]["s1"])
        tab_raw[s] = np.concatenate(parts, axis=1).astype(np.float32) if parts else np.zeros((len(data["symbols"][s]["y"]), 0), dtype=np.float32)

    # Fit scalers STRICTLY on tr_i!
    tf_sc = {}
    for tf in tfs:
        tr_cat = np.concatenate([tf_raw[s][tf][tr_i] for s in syms_tr], axis=0).astype(np.float64)
        mu = tr_cat.mean(axis=0).astype(np.float32)
        sd = (tr_cat.std(axis=0) + 1e-6).astype(np.float32)
        tf_sc[tf] = (mu, sd)

    n_tab = tab_raw[syms_tr[0]].shape[1]
    if n_tab > 0:
        tab_cat = np.concatenate([tab_raw[s][tr_i] for s in syms_tr], axis=0).astype(np.float64)
        t_mu = tab_cat.mean(axis=0).astype(np.float32)
        t_sd = (tab_cat.std(axis=0) + 1e-6).astype(np.float32)
    else:
        t_mu, t_sd = None, None

    def _pack(idxs: np.ndarray):
        tfd = {}
        for tf in tfs:
            mu, sd = tf_sc[tf]
            arr = np.concatenate([np.clip((tf_raw[s][tf][idxs] - mu) / sd, -6.0, 6.0) for s in syms_tr], axis=0)
            tfd[tf] = torch.from_numpy(arr).to(device)
        if n_tab > 0:
            t_arr = np.concatenate([np.clip((tab_raw[s][idxs] - t_mu) / t_sd, -6.0, 6.0) for s in syms_tr], axis=0)
            tab_t = torch.from_numpy(t_arr).to(device)
        else:
            tab_t = None
        aid = np.concatenate([np.full(len(idxs), 0 if s == "BTCUSDT" else 1, dtype=np.int64) for s in syms_tr], axis=0)
        y = np.concatenate([data["symbols"][s]["y"][idxs] for s in syms_tr], axis=0).astype(np.float32)
        return tfd, tab_t, torch.from_numpy(aid).to(device), torch.from_numpy(y).to(device)

    tr_tf, tr_tab, tr_aid, tr_y = _pack(tr_i)
    va_tf, va_tab, va_aid, va_y = _pack(va_i)
    n_tr = len(tr_y)

    # Compute vol-scaled auxiliary return target strictly normalized by train std
    y_std = float(tr_y.std().item()) + 1e-6
    tr_y_aux = torch.clamp(tr_y / y_std, -3.0, 3.0)
    # Soft label-smoothed binary targets
    tr_yb_raw = (tr_y > 0).float()
    tr_yb = tr_yb_raw * (1.0 - label_smooth) + 0.5 * label_smooth
    if use_mag_weight:
        med_abs = float(torch.median(tr_y.abs()).item()) + 1e-6
        tr_sw = torch.clamp(tr_y.abs() / med_abs, 0.35, 2.5)
        tr_sw = tr_sw / tr_sw.mean()
    else:
        tr_sw = torch.ones_like(tr_y)

    # Exclude exact zero-return rows from direction loss
    tr_nz = (tr_y != 0).float()
    va_nz = (va_y != 0)
    va_yb = (va_y > 0).float()

    tf_dims = {tf: tr_tf[tf].shape[1] for tf in tfs}
    if arch == "lin":
        model = KronosMTFv2LinearSkip(tf_dims, n_tab=n_tab, dropout=dropout, noise_std=noise_std, use_asset_emb=joint_assets).to(device)
    elif arch == "film":
        model = KronosMTFv2GatedFiLM(
            tf_dims, n_tab=n_tab, proj_dim=proj_dim, tab_dim=tab_dim,
            dropout=dropout, noise_std=noise_std, use_asset_emb=joint_assets, use_linear_skip=True,
        ).to(device)
    elif arch == "corr_xattn":
        model = KronosMTFv2CorrTransformer(
            tf_dims, n_tab=n_tab, d_model=d_model, n_heads=4,
            dropout=dropout, noise_std=noise_std, use_linear_skip=True,
        ).to(device)
    else:
        raise ValueError(arch)

    n_params = count_trainable(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_score = float("inf")
    best_state = copy.deepcopy(ema_state)
    best_ep = 0
    no_imp = 0
    gen = torch.Generator(device=device).manual_seed(seed)

    # Note: for final test run where va_i IS the test set, we must NOT early-stop on test!
    # In CV mode, early-stop on val BCE loss (standard). In final mode we pass fixed `epochs` with patience=9999.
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
            w_b = tr_sw[ib] * tr_nz[ib]

            optimizer.zero_grad(set_to_none=True)
            out = model(tf_b, tab_b, aid_b)
            bce = F.binary_cross_entropy_with_logits(out["logit"], yb_b, reduction="none")
            loss_dir = (bce * w_b).sum() / w_b.sum().clamp_min(1.0)
            loss = loss_dir
            if aux_ret_w > 0.0:
                loss_aux = F.huber_loss(out["ret_pred"], ya_b, delta=1.0)
                loss = loss + aux_ret_w * loss_aux
            if "branch_logits" in out:
                bl = out["branch_logits"]
                bl_loss = F.binary_cross_entropy_with_logits(
                    bl, yb_b.unsqueeze(1).expand_as(bl), reduction="none"
                ).mean(dim=1)
                loss = loss + 0.15 * ((bl_loss * w_b).sum() / w_b.sum().clamp_min(1.0))

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            # EMA update
            with torch.no_grad():
                for k_s, v_s in model.state_dict().items():
                    if v_s.is_floating_point():
                        ema_state[k_s].mul_(ema_decay).add_(v_s, alpha=1.0 - ema_decay)
                    else:
                        ema_state[k_s].copy_(v_s)
        scheduler.step()

        # Evaluate EMA model on va_i (strictly validation fold during CV!)
        if patience < 999:
            cur_backup = copy.deepcopy(model.state_dict())
            model.load_state_dict(ema_state)
            model.eval()
            with torch.no_grad():
                out_v = model(va_tf, va_tab, va_aid)
                va_loss = float(F.binary_cross_entropy_with_logits(out_v["logit"][va_nz], va_yb[va_nz]).item())
            model.load_state_dict(cur_backup)
            if va_loss < best_score - 1e-6:
                best_score = va_loss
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
    with torch.no_grad():
        out_v = model(va_tf, va_tab, va_aid)
        probs_all = torch.sigmoid(out_v["logit"]).cpu().numpy()
        weights_all = out_v["weights"].cpu().numpy() if "weights" in out_v else None

    n_va = len(va_i)
    preds = {}
    w_dict = {}
    for j, s in enumerate(syms_tr):
        preds[s] = probs_all[j * n_va : (j + 1) * n_va]
        if weights_all is not None:
            w_dict[s] = weights_all[j * n_va : (j + 1) * n_va]

    payload = {
        "state_dict": {k: v.cpu() for k, v in best_state.items()},
        "best_ep": best_ep,
        "arch": arch,
        "tfs": list(tfs),
        "pool_mode": pool_mode,
        "use_tab": use_tab,
        "use_s1": use_s1,
        "use_emb_corr": use_emb_corr,
        "joint_assets": joint_assets,
        "tf_sc": tf_sc,
        "t_mu": t_mu,
        "t_sd": t_sd,
        "tf_dims": tf_dims,
        "n_tab": n_tab,
        "weights_mean": {s: w_dict[s].mean(axis=0).tolist() for s in w_dict},
    }
    return preds, payload, n_params


def run_torch_cv(
    data: dict[str, Any],
    folds: list[tuple[np.ndarray, np.ndarray, str]],
    name: str,
    seeds: tuple[int, ...] = (42, 123, 2026),
    device: str = "cuda",
    **kw: Any,
) -> dict[str, Any]:
    oof: dict[str, dict[str, np.ndarray]] = {s: {} for s in SYMBOLS}
    fold_metrics = []
    n_params = 0
    best_eps = []
    w_means = []

    for tr_i, va_i, fname in folds:
        if kw.get("joint_assets", True):
            p_acc = {s: [] for s in SYMBOLS}
            for sd in seeds:
                preds, pl, n_params = train_torch_fold(data, tr_i, va_i, seed=sd, device=device, **kw)
                best_eps.append(pl["best_ep"])
                if pl["weights_mean"]:
                    w_means.append(pl["weights_mean"])
                for s in SYMBOLS:
                    p_acc[s].append(preds[s])
            preds_avg = {s: np.mean(p_acc[s], axis=0) for s in SYMBOLS}
        else:
            preds_avg = {}
            for s in SYMBOLS:
                p_acc = []
                for sd in seeds:
                    pr, pl, n_params = train_torch_fold(data, tr_i, va_i, seed=sd, device=device, target_sym=s, **kw)
                    best_eps.append(pl["best_ep"])
                    p_acc.append(pr[s])
                preds_avg[s] = np.mean(p_acc, axis=0)

        for s in SYMBOLS:
            sd_d = data["symbols"][s]
            m = eval_probs(sd_d["y"][va_i], preds_avg[s], sd_d["y_lag5m"][va_i])
            fold_metrics.append({"fold": fname, "symbol": s, **m})
            oof[s][fname] = preds_avg[s]

    df_fm = pd.DataFrame(fold_metrics)
    f4 = df_fm[df_fm["fold"] == "F4_exact_val"]
    return {
        "name": name,
        "trainable_params": n_params,
        "avg_best_ep": float(np.mean(best_eps)),
        "cv_da_mean": float(df_fm["da"].mean()),
        "cv_da_btc": float(df_fm[df_fm["symbol"] == "BTCUSDT"]["da"].mean()),
        "cv_da_eth": float(df_fm[df_fm["symbol"] == "ETHUSDT"]["da"].mean()),
        "cv_ic_mean": float(df_fm["ic"].mean()),
        "cv_auc_mean": float(df_fm["auc"].mean()),
        "cv_da_lag5m_mean": float(df_fm["da_lag5m"].mean()),
        "cv_ic_lag5m_mean": float(df_fm["ic_lag5m"].mean()),
        "f4_da_mean": float(f4["da"].mean()),
        "f4_da_btc": float(f4[f4["symbol"] == "BTCUSDT"]["da"].iloc[0]),
        "f4_da_eth": float(f4[f4["symbol"] == "ETHUSDT"]["da"].iloc[0]),
        "f4_ic_mean": float(f4["ic"].mean()),
        "pred_up_mean": float(df_fm["pred_up_pct"].mean()),
        "folds": fold_metrics,
        "weights_sample": w_means[-1] if w_means else {},
        "oof": {s: {k: v.tolist() for k, v in d.items()} for s, d in oof.items()},
    }


def main_cv() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"=== V2 WALK-FORWARD CV (STRICTLY PRE-TEST, ZERO TEST PEEKING) | device={device} ===")
    data = load_v2_bundle(include_test=False)
    n_pre = len(data["symbols"]["BTCUSDT"]["y"])
    folds = make_expanding_folds(n_pre, n_val_fixed=3247, purge=4)
    print(f"Pre-test rows={n_pre:,} | 4 purged folds: {[f[2] for f in folds]}")

    all_res = []
    def _log(r: dict[str, Any]) -> None:
        all_res.append(r)
        print(
            f"  {r['name']:36s} | CV_DA={r['cv_da_mean']:5.2f}% (B:{r['cv_da_btc']:5.2f} E:{r['cv_da_eth']:5.2f}) "
            f"| CV_IC={r['cv_ic_mean']:+.4f} AUC={r['cv_auc_mean']:.4f} | lag5m={r['cv_da_lag5m_mean']:5.2f}%({r['cv_ic_lag5m_mean']:+.4f}) "
            f"| F4={r['f4_da_mean']:5.2f}% (B:{r['f4_da_btc']:5.2f} E:{r['f4_da_eth']:5.2f}) | UP%={r['pred_up_mean']:4.1f}%"
        )

    print("\n--- A. LOSS FIX & TIMEFRAME ABLATIONS (SKLEARN PROBES) ---")
    _log(run_sklearn_cv(data, folds, "A0_old4TF_ridge_v1loss", OLD_TFS, "last", True, False, False, False, "ridge", 1e-5, False))
    _log(run_sklearn_cv(data, folds, "A1_old4TF_logreg_C1e4", OLD_TFS, "last", True, False, False, False, "logreg", 1e-4, False))
    _log(run_sklearn_cv(data, folds, "A2_old4TF_logreg_joint", OLD_TFS, "last", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A3_5m_only_logreg_joint", ("5m",), "last", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A4_4h_only_logreg_joint", ("4h",), "last", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A5_5m_1h_4h_logreg_joint", ("5m","1h","4h"), "last", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A6_5m15m30m1h4h_logreg_jt", ("5m","15m","30m","1h","4h"), "last", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A7_all7TF_logreg_joint", ALL_7_TFS, "last", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A8_all7TF_lastmean_logreg_jt", ALL_7_TFS, "last_mean", True, False, False, False, "logreg", 5e-5, True))
    _log(run_sklearn_cv(data, folds, "A9_all7TF_last4_logreg_jt", ALL_7_TFS, "last4", True, False, False, False, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A10_all7TF_s1_corr_logreg_jt", ALL_7_TFS, "last", True, False, True, True, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "A11_all7TF_C3e5_magW_jt", ALL_7_TFS, "last", True, False, True, True, "logreg", 3e-5, True, use_mag_weight=True))

    print("\n--- B. MARKET / ORDER-FLOW / CROSS-TF / CROSS-ASSET FEATURES ---")
    _log(run_sklearn_cv(data, folds, "B0_tab_only_logreg_sep", (), "last", False, True, False, False, "logreg", 1e-3, False))
    _log(run_sklearn_cv(data, folds, "B1_tab_only_logreg_joint", (), "last", False, True, False, False, "logreg", 1e-3, True))
    _log(run_sklearn_cv(data, folds, "B2_tab_only_logreg_C3e4_jt", (), "last", False, True, False, False, "logreg", 3e-4, True))
    _log(run_sklearn_cv(data, folds, "B3_tab_only_hgb_joint", (), "last", False, True, False, False, "hgb", 1e-3, True))
    _log(run_sklearn_cv(data, folds, "B4_kronos7_plus_tab_lr_jt", ALL_7_TFS, "last", True, True, True, True, "logreg", 1e-4, True))
    _log(run_sklearn_cv(data, folds, "B5_kronos7_plus_tab_lr_C3e5", ALL_7_TFS, "last", True, True, True, True, "logreg", 3e-5, True))
    _log(run_sklearn_cv(data, folds, "B6_kronos514_plus_tab_lr_jt", ("5m","15m","30m","1h","4h"), "last", True, True, True, True, "logreg", 5e-5, True))
    _log(run_sklearn_cv(data, folds, "B7_kronos7_tab_hgb_svd32_jt", ALL_7_TFS, "last", True, True, True, True, "hgb", 1e-4, True, svd_dim=32))
    _log(run_sklearn_cv(data, folds, "B8_kronos7_tab_lr_magW_jt", ALL_7_TFS, "last", True, True, True, True, "logreg", 5e-5, True, use_mag_weight=True))

    print("\n--- C. KRONOS-MTF V2 NEURAL ARCHITECTURES (GPU, 3 SEEDS, EMA + COSINE + HIGH WD) ---")
    t0 = time.perf_counter()
    _log(run_torch_cv(data, folds, "C1_v2_lin_7TF_kronos_only", arch="lin", tfs=ALL_7_TFS, pool_mode="last", use_tab=False, use_s1=True, use_emb_corr=True, joint_assets=True, lr=8e-4, weight_decay=0.5, epochs=30, dropout=0.5, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, patience=8))
    _log(run_torch_cv(data, folds, "C2_v2_film_7TF_kronos_only", arch="film", tfs=ALL_7_TFS, pool_mode="last", use_tab=False, use_s1=True, use_emb_corr=True, joint_assets=True, lr=6e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48, patience=8))
    _log(run_torch_cv(data, folds, "C3_v2_film_7TF_full_magW", arch="film", tfs=ALL_7_TFS, pool_mode="last", use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True, lr=6e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=True, proj_dim=48, tab_dim=48, patience=8))
    _log(run_torch_cv(data, folds, "C4_v2_film_7TF_full_unw", arch="film", tfs=ALL_7_TFS, pool_mode="last", use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True, lr=6e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48, tab_dim=48, patience=8))
    _log(run_torch_cv(data, folds, "C5_v2_film_514_full_unw", arch="film", tfs=("5m","15m","30m","1h","4h"), pool_mode="last", use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True, lr=6e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48, tab_dim=48, patience=8))
    _log(run_torch_cv(data, folds, "C6_v2_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, pool_mode="last", use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True, lr=5e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, d_model=64, patience=8))
    _log(run_torch_cv(data, folds, "C7_v2_film_7TF_lmean_full", arch="film", tfs=ALL_7_TFS, pool_mode="last_mean", use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True, lr=5e-4, weight_decay=0.5, epochs=30, dropout=0.60, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=32, tab_dim=48, patience=8))
    print(f"  (PyTorch CV block finished in {time.perf_counter() - t0:.1f}s)")

    # Print ranked leaderboard by CV DA (and IC)
    ranked = sorted(all_res, key=lambda d: d["cv_da_mean"], reverse=True)
    print("\n=== PRE-TEST WALK-FORWARD CV LEADERBOARD (TOP 12) ===")
    for r in ranked[:12]:
        print(f"  {r['name']:36s} | CV_DA={r['cv_da_mean']:5.2f}% (lag5m={r['cv_da_lag5m_mean']:5.2f}%) | CV_IC={r['cv_ic_mean']:+.4f} | AUC={r['cv_auc_mean']:.4f} | F4={r['f4_da_mean']:5.2f}% | params={r.get('trainable_params', '-')}")

    # Test clean pre-test ensembles (combining diverse model families strictly on OOF CV!)
    by_name = {r["name"]: r for r in all_res}
    ens_specs = [
        ("ENS_kronos_plus_tab_lr", ["A10_all7TF_s1_corr_logreg_jt", "B2_tab_only_logreg_C3e4_jt"], [0.5, 0.5]),
        ("ENS_film_plus_lr_plus_hgb", ["C4_v2_film_7TF_full_unw", "B5_kronos7_plus_tab_lr_C3e5", "B3_tab_only_hgb_joint"], [0.4, 0.4, 0.2]),
        ("ENS_top3_diverse", ["C4_v2_film_7TF_full_unw", "C6_v2_corr_xattn_7TF_full", "B5_kronos7_plus_tab_lr_C3e5", "B3_tab_only_hgb_joint"], [0.30, 0.25, 0.30, 0.15]),
        ("ENS_kronos_only_mtf", ["C1_v2_lin_7TF_kronos_only", "C2_v2_film_7TF_kronos_only", "A10_all7TF_s1_corr_logreg_jt"], [0.35, 0.35, 0.30]),
    ]
    print("\n--- D. DIVERSE ENSEMBLES (OOF CV ONLY) ---")
    for ename, members, ws in ens_specs:
        fms = []
        for _, va_i, fname in folds:
            for s in SYMBOLS:
                p_b = sum(w * np.array(by_name[m]["oof"][s][fname]) for m, w in zip(members, ws))
                sd_d = data["symbols"][s]
                fms.append({"fold": fname, "symbol": s, **eval_probs(sd_d["y"][va_i], p_b, sd_d["y_lag5m"][va_i])})
        df_fm = pd.DataFrame(fms)
        f4 = df_fm[df_fm["fold"] == "F4_exact_val"]
        rec = {
            "name": ename,
            "members": members,
            "weights": ws,
            "cv_da_mean": float(df_fm["da"].mean()),
            "cv_da_btc": float(df_fm[df_fm["symbol"] == "BTCUSDT"]["da"].mean()),
            "cv_da_eth": float(df_fm[df_fm["symbol"] == "ETHUSDT"]["da"].mean()),
            "cv_ic_mean": float(df_fm["ic"].mean()),
            "cv_auc_mean": float(df_fm["auc"].mean()),
            "cv_da_lag5m_mean": float(df_fm["da_lag5m"].mean()),
            "cv_ic_lag5m_mean": float(df_fm["ic_lag5m"].mean()),
            "f4_da_mean": float(f4["da"].mean()),
            "f4_da_btc": float(f4[f4["symbol"] == "BTCUSDT"]["da"].iloc[0]),
            "f4_da_eth": float(f4[f4["symbol"] == "ETHUSDT"]["da"].iloc[0]),
            "pred_up_mean": float(df_fm["pred_up_pct"].mean()),
            "folds": fms,
        }
        _log(rec)

    # Save compact JSON (strip giant oof arrays for readable summary, keep full separate if needed)
    slim = [{k: v for k, v in r.items() if k != "oof"} for r in all_res]
    with open(OUT_DIR / "cv_results_summary.json", "w", encoding="utf-8") as f:
        json.dump(slim, f, indent=2)
    print(f"\nSaved {OUT_DIR / 'cv_results_summary.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=["cv"], default="cv")
    args = parser.parse_args()
    if args.phase == "cv":
        main_cv()


if __name__ == "__main__":
    main()
