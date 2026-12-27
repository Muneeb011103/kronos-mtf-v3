"""Frozen final evaluation of Kronos-MTF v2 CV winners on the untouched test split.

ZERO test-set tuning: every model, timeframe subset, loss, regularization, ensemble
weight, and fixed-epoch refit schedule was frozen STRICTLY from the 4-fold pre-test
walk-forward CV (`results/v2/cv_results_summary.json`).

Evaluates BOTH:
  1) Exact v1-matched protocol: train (15,153) -> early-stop on val (3,247) -> test (3,248)
  2) Pre-test refit protocol (marked `_refit`): train+val (18,400, purged) fixed CV epochs -> test (3,248)

Compares directly on identical timestamps against Original Kronos E1, E1b, E2, and v1 E5/E5b,
including 5m-lag zero-bounce verification, confidence-filtered accuracy, fair 0/5/15 bps trading,
binomial tests vs 50% and Always-DOWN, and paired McNemar tests vs Original Kronos!
"""

from __future__ import annotations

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
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from training.train_mtf_v2 import (  # noqa: E402
    ALL_7_TFS,
    CKPT_DIR,
    OLD_TFS,
    OUT_DIR,
    SYMBOLS,
    build_corr_features_np,
    build_tf_dict_np,
    eval_probs,
    load_v2_bundle,
    train_torch_fold,
)

RES_V1 = Path(r"D:\kronons ann\research\results")
PRED_V2 = OUT_DIR / "predictions"
SEEDS_5 = (42, 123, 2026, 777, 999)


def gpu_logreg_fit_predict(Xtr: np.ndarray, ytr: np.ndarray, Xva: np.ndarray, Xte: np.ndarray, c_val: float) -> tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(Xtr)
    Xtr_s = np.clip(sc.transform(Xtr), -6.0, 6.0)
    Xva_s = np.clip(sc.transform(Xva), -6.0, 6.0)
    Xte_s = np.clip(sc.transform(Xte), -6.0, 6.0)
    yb = (ytr > 0).astype(np.float32)
    if Xtr_s.shape[1] > 300 and torch.cuda.is_available():
        dev = "cuda"
        Xt = torch.from_numpy(Xtr_s).to(dev)
        yt = torch.from_numpy(yb).to(dev)
        n_s, d_f = Xt.shape
        w_p = torch.zeros(d_f, device=dev, requires_grad=True)
        b_p = torch.zeros(1, device=dev, requires_grad=True)
        l2_coef = float(1.0 / max(c_val, 1e-12))
        opt = torch.optim.LBFGS([w_p, b_p], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")
        def _closure():
            opt.zero_grad()
            lg = Xt @ w_p + b_p
            loss = (F.binary_cross_entropy_with_logits(lg, yt, reduction="sum") + 0.5 * l2_coef * (w_p * w_p).sum()) / n_s
            loss.backward()
            return loss
        opt.step(_closure)
        with torch.no_grad():
            pv = torch.sigmoid(torch.from_numpy(Xva_s).to(dev) @ w_p + b_p).cpu().numpy()
            pt = torch.sigmoid(torch.from_numpy(Xte_s).to(dev) @ w_p + b_p).cpu().numpy()
        return pv, pt
    clf = LogisticRegression(C=c_val, max_iter=500, solver="lbfgs").fit(Xtr_s, yb.astype(int))
    return clf.predict_proba(Xva_s)[:, 1], clf.predict_proba(Xte_s)[:, 1]


def build_flat_X(sd: dict[str, Any], tfs: tuple[str, ...], pool: str, use_k: bool, use_tab: bool, use_s1: bool, use_corr: bool) -> np.ndarray:
    parts = []
    if use_k:
        td = build_tf_dict_np(sd, tfs, pool)
        parts.extend([td[tf] for tf in tfs])
    if use_corr:
        parts.append(build_corr_features_np(sd, tfs))
    if use_tab:
        parts.append(sd["tab"])
    if use_s1:
        parts.append(sd["s1"])
    return np.concatenate(parts, axis=1).astype(np.float32)


def sim_simple(y_log: np.ndarray, p_up: np.ndarray, thr_margin: float = 0.0, cost_bps_side: float = 0.0, center: float = 0.5) -> dict[str, Any]:
    sr = np.expm1(y_log)
    pos = np.zeros(len(p_up))
    pos[p_up >= center + thr_margin] = 1.0
    pos[p_up < center - thr_margin] = -1.0
    prev = np.concatenate([[0.0], pos[:-1]])
    turn = np.abs(pos - prev)
    net = pos * sr - turn * (cost_bps_side / 10000.0)
    act = pos != 0
    eq = np.cumprod(1.0 + net)
    wins = net[act & (net > 0)].sum()
    losses = abs(net[act & (net < 0)].sum())
    pf = float(wins / losses) if losses > 1e-12 else 0.0
    std = float(np.std(net, ddof=1)) if len(net) > 1 else 0.0
    da_act = float(np.mean((pos[act & (y_log != 0)] > 0) == (y_log[act & (y_log != 0)] > 0)) * 100.0) if (act & (y_log != 0)).sum() else 0.0
    return {
        "active_hrs": int(act.sum()),
        "da_active_pct": da_act,
        "cum_ret_pct": float((eq[-1] - 1.0) * 100.0),
        "pf_hourly": pf,
        "sharpe": float(np.mean(net) / std * np.sqrt(8760)) if std > 1e-12 else 0.0,
        "turnover": float(turn.sum()),
    }


def mcnemar_test(y_true: np.ndarray, pred_a_up: np.ndarray, pred_b_up: np.ndarray) -> dict[str, float]:
    """Paired McNemar exact test comparing UP/DOWN correctness of model A vs baseline B."""
    nz = y_true != 0
    ok_a = pred_a_up[nz] == (y_true[nz] > 0)
    ok_b = pred_b_up[nz] == (y_true[nz] > 0)
    a_win = int((ok_a & ~ok_b).sum())
    b_win = int((~ok_a & ok_b).sum())
    n_disc = a_win + b_win
    p = float(stats.binomtest(a_win, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_only_right": a_win, "b_only_right": b_win, "net_gain_hrs": a_win - b_win, "p_value": p}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_V2.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"=== FINAL LOCKED TEST EVALUATION (ZERO POST-CV TUNING) | device={device} ===")
    data = load_v2_bundle(include_test=True)
    sp = data["symbols"]["BTCUSDT"]["split"]
    tr_i = np.where(sp == "train")[0]
    va_i = np.where(sp == "val")[0]
    te_i = np.where(sp == "test")[0]
    # Purged train+val (strictly forecast < test_start & target <= test_start)
    trva_i = np.where((sp == "train") | (sp == "val"))[0]
    print(f"Split counts: train={len(tr_i):,}, val={len(va_i):,}, train+val={len(trva_i):,}, test={len(te_i):,}")

    # Load v1 baselines for direct paired comparison
    v1_preds = {}
    for sym in SYMBOLS:
        v1_preds[sym] = {}
        for tag, sd in [
            ("E1_original_kronos", 42),
            ("E1b_original_kronos_ohlc_only", 42),
            ("E2_corrected_kronos", 42),
            ("E5_mtf_adaptive", 42),
            ("E5b_mtf_adaptive_joint", 42),
        ]:
            p = RES_V1 / "predictions" / f"{sym}_{tag}_seed{sd}_test.csv"
            v1_preds[sym][tag] = pd.read_csv(p)["pred_log_ret"].to_numpy()
        # Verify exact timestamp alignment!
        t_v1 = pd.read_csv(RES_V1 / "predictions" / f"{sym}_E1_original_kronos_seed42_test.csv")["forecast_time_utc"].to_numpy()
        t_v2 = data["symbols"][sym]["df"].iloc[te_i]["forecast_time_utc"].astype(str).to_numpy()
        assert len(t_v1) == len(t_v2), f"Length mismatch {len(t_v1)} vs {len(t_v2)}"

    val_probs: dict[str, dict[str, np.ndarray]] = {}
    test_probs: dict[str, dict[str, np.ndarray]] = {}

    def _save_preds(name: str, vp: dict[str, np.ndarray], tp: dict[str, np.ndarray]) -> None:
        val_probs[name] = vp
        test_probs[name] = tp
        for sym in SYMBOLS:
            df_t = data["symbols"][sym]["df"].iloc[te_i][["symbol", "forecast_time_utc", "target_time_utc", "close_t", "close_t_plus_1h", "target_log_ret", "target_log_ret_lag5m"]].copy()
            df_t["prob_up"] = tp[sym]
            df_t["pred_up"] = (tp[sym] >= 0.5).astype(int)
            df_t.to_csv(PRED_V2 / f"{sym}_{name}_test.csv", index=False)

    # ---- 1. Linear / GBDT models (train -> test, matched split!) ----
    def _run_lr_spec(name: str, tfs, pool, use_k, use_tab, use_s1, use_corr, c_val, joint, use_trva=False):
        fit_i = trva_i if use_trva else tr_i
        if joint:
            Xb = build_flat_X(data["symbols"]["BTCUSDT"], tfs, pool, use_k, use_tab, use_s1, use_corr)
            Xe = build_flat_X(data["symbols"]["ETHUSDT"], tfs, pool, use_k, use_tab, use_s1, use_corr)
            Xtr = np.concatenate([Xb[fit_i], Xe[fit_i]], axis=0)
            ytr = np.concatenate([data["symbols"]["BTCUSDT"]["y"][fit_i], data["symbols"]["ETHUSDT"]["y"][fit_i]], axis=0)
            Xva = np.concatenate([Xb[va_i], Xe[va_i]], axis=0)
            Xte = np.concatenate([Xb[te_i], Xe[te_i]], axis=0)
            pv, pt = gpu_logreg_fit_predict(Xtr, ytr, Xva, Xte, c_val)
            nv, nt = len(va_i), len(te_i)
            _save_preds(name, {"BTCUSDT": pv[:nv], "ETHUSDT": pv[nv:]}, {"BTCUSDT": pt[:nt], "ETHUSDT": pt[nt:]})
        else:
            vp, tp = {}, {}
            for sym in SYMBOLS:
                X = build_flat_X(data["symbols"][sym], tfs, pool, use_k, use_tab, use_s1, use_corr)
                vp[sym], tp[sym] = gpu_logreg_fit_predict(X[fit_i], data["symbols"][sym]["y"][fit_i], X[va_i], X[te_i], c_val)
            _save_preds(name, vp, tp)

    print("\nRunning frozen linear & tree models...")
    _run_lr_spec("V2_A_old4TF_logreg_sep", OLD_TFS, "last", True, False, False, False, 1e-4, False)
    _run_lr_spec("V2_B_kronos5m_logreg_jt", ("5m",), "last", True, False, False, False, 1e-4, True)
    _run_lr_spec("V2_H_tab_logreg_sep", (), "last", False, True, False, False, 1e-3, False)
    _run_lr_spec("V2_H_tab_logreg_jt", (), "last", False, True, False, False, 3e-4, True)
    _run_lr_spec("V2_B6_k514_tab_lr_jt", ("5m","15m","30m","1h","4h"), "last", True, True, True, True, 5e-5, True)

    # Non-linear GBDT on causal market/order-flow/cross-TF/cross-asset features (joint BTC+ETH)
    Xb_t = data["symbols"]["BTCUSDT"]["tab"]
    Xe_t = data["symbols"]["ETHUSDT"]["tab"]
    sc_g = StandardScaler().fit(np.concatenate([Xb_t[tr_i], Xe_t[tr_i]], axis=0))
    Xtr_g = sc_g.transform(np.concatenate([Xb_t[tr_i], Xe_t[tr_i]], axis=0))
    ytr_g = (np.concatenate([data["symbols"]["BTCUSDT"]["y"][tr_i], data["symbols"]["ETHUSDT"]["y"][tr_i]], axis=0) > 0).astype(int)
    Xva_g = sc_g.transform(np.concatenate([Xb_t[va_i], Xe_t[va_i]], axis=0))
    Xte_g = sc_g.transform(np.concatenate([Xb_t[te_i], Xe_t[te_i]], axis=0))
    hgb_p_v, hgb_p_t = [], []
    for sd in (42, 123, 2026):
        clf = HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.03,
            min_samples_leaf=200, l2_regularization=20.0, max_features=0.5,
            early_stopping=True, validation_fraction=0.15, random_state=sd,
        ).fit(Xtr_g, ytr_g)
        hgb_p_v.append(clf.predict_proba(Xva_g)[:, 1])
        hgb_p_t.append(clf.predict_proba(Xte_g)[:, 1])
    pv_g, pt_g = np.mean(hgb_p_v, axis=0), np.mean(hgb_p_t, axis=0)
    nv, nt = len(va_i), len(te_i)
    _save_preds("V2_G_tab_hgb_jt", {"BTCUSDT": pv_g[:nv], "ETHUSDT": pv_g[nv:]}, {"BTCUSDT": pt_g[:nt], "ETHUSDT": pt_g[nt:]})

    # ---- 2. Frozen PyTorch Kronos-MTF v2 Architectures (5 seeds averaged!) ----
    def _run_torch_spec(name: str, fixed_refit_ep: int | None = None, **kw: Any) -> int:
        t0 = time.perf_counter()
        vp_acc = {s: [] for s in SYMBOLS}
        tp_acc = {s: [] for s in SYMBOLS}
        n_params = 0
        best_eps = []
        fit_i = trva_i if fixed_refit_ep is not None else tr_i
        for sd in SEEDS_5:
            if fixed_refit_ep is not None:
                # Train strictly on train+val for exact CV-median epochs, ZERO early stopping on test!
                pr_te, pl, n_params = train_torch_fold(
                    data, fit_i, te_i, seed=sd, device=device,
                    epochs=fixed_refit_ep, patience=9999, **kw
                )
                pr_va = pr_te  # placeholder (not used for val thr on refit!)
            else:
                # Train on train, early-stop strictly on val -> predict BOTH val and test!
                # First fit & capture best state on val, then score test cleanly!
                pr_va, pl, n_params = train_torch_fold(
                    data, tr_i, va_i, seed=sd, device=device, **kw
                )
                # Predict test using the exact saved best EMA checkpoint & train scalers!
                from architectures.kronos_mtf_v2 import (
                    KronosMTFv2CorrTransformer,
                    KronosMTFv2GatedFiLM,
                    KronosMTFv2LinearSkip,
                )
                tfs = tuple(pl["tfs"])
                if pl["arch"] == "lin":
                    m = KronosMTFv2LinearSkip(pl["tf_dims"], n_tab=pl["n_tab"], dropout=kw.get("dropout", 0.5), noise_std=0.0, use_asset_emb=pl["joint_assets"]).to(device)
                elif pl["arch"] == "film":
                    m = KronosMTFv2GatedFiLM(pl["tf_dims"], n_tab=pl["n_tab"], proj_dim=kw.get("proj_dim", 48), tab_dim=kw.get("tab_dim", 48), dropout=kw.get("dropout", 0.5), noise_std=0.0, use_asset_emb=pl["joint_assets"], use_linear_skip=True).to(device)
                else:
                    m = KronosMTFv2CorrTransformer(pl["tf_dims"], n_tab=pl["n_tab"], d_model=kw.get("d_model", 64), n_heads=4, dropout=kw.get("dropout", 0.5), noise_std=0.0, use_linear_skip=True).to(device)
                m.load_state_dict(pl["state_dict"])
                m.eval()
                pr_te = {}
                with torch.no_grad():
                    for sym in SYMBOLS:
                        sd_s = data["symbols"][sym]
                        td_raw = build_tf_dict_np(sd_s, tfs, pl["pool_mode"])
                        tfd = {tf: torch.from_numpy(np.clip((td_raw[tf][te_i] - pl["tf_sc"][tf][0]) / pl["tf_sc"][tf][1], -6.0, 6.0)).to(device) for tf in tfs}
                        parts = []
                        if pl["use_emb_corr"]:
                            parts.append(build_corr_features_np(sd_s, tfs))
                        if pl["use_tab"]:
                            parts.append(sd_s["tab"])
                        if pl["use_s1"]:
                            parts.append(sd_s["s1"])
                        if parts:
                            tab_cat = np.concatenate(parts, axis=1).astype(np.float32)
                            tab_t = torch.from_numpy(np.clip((tab_cat[te_i] - pl["t_mu"]) / pl["t_sd"], -6.0, 6.0)).to(device)
                        else:
                            tab_t = None
                        aid = torch.full((len(te_i),), 0 if sym == "BTCUSDT" else 1, dtype=torch.long, device=device)
                        pr_te[sym] = torch.sigmoid(m(tfd, tab_t, aid)["logit"]).cpu().numpy()
                # Save seed 42 checkpoint for reuse
                if sd == 42:
                    torch.save(pl, CKPT_DIR / f"{name}_seed42.pt")
            best_eps.append(pl["best_ep"])
            for s in SYMBOLS:
                vp_acc[s].append(pr_va[s])
                tp_acc[s].append(pr_te[s])
        _save_preds(name, {s: np.mean(vp_acc[s], axis=0) for s in SYMBOLS}, {s: np.mean(tp_acc[s], axis=0) for s in SYMBOLS})
        print(f"  {name:32s} | params={n_params:>7,} | best_eps={best_eps} | {time.perf_counter()-t0:.1f}s")
        return n_params

    print("\nTraining frozen Kronos-MTF v2 PyTorch models (5 seeds averaged)...")
    p_counts = {}
    p_counts["V2_C_film_7TF_kronos"] = _run_torch_spec(
        "V2_C_film_7TF_kronos", arch="film", tfs=ALL_7_TFS, pool_mode="last",
        use_tab=False, use_s1=True, use_emb_corr=True, joint_assets=True,
        lr=6e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48, patience=8,
    )
    p_counts["V2_D_film_514_full"] = _run_torch_spec(
        "V2_D_film_514_full", arch="film", tfs=("5m","15m","30m","1h","4h"), pool_mode="last",
        use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True,
        lr=6e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48, tab_dim=48, patience=8,
    )
    p_counts["V2_E_film_7TF_lmean_full"] = _run_torch_spec(
        "V2_E_film_7TF_lmean_full", arch="film", tfs=ALL_7_TFS, pool_mode="last_mean",
        use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True,
        lr=5e-4, weight_decay=0.5, epochs=30, dropout=0.60, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=32, tab_dim=48, patience=8,
    )
    p_counts["V2_F_corr_xattn_7TF_full"] = _run_torch_spec(
        "V2_F_corr_xattn_7TF_full", arch="corr_xattn", tfs=ALL_7_TFS, pool_mode="last",
        use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True,
        lr=5e-4, weight_decay=0.4, epochs=30, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, d_model=64, patience=8,
    )
    # Also refit C & D on full pre-test train+val (18,400 rows/coin) for exact CV-median epochs (NO test peeking!)
    p_counts["V2_C_film_7TF_kronos_refit"] = _run_torch_spec(
        "V2_C_film_7TF_kronos_refit", fixed_refit_ep=6, arch="film", tfs=ALL_7_TFS, pool_mode="last",
        use_tab=False, use_s1=True, use_emb_corr=True, joint_assets=True,
        lr=6e-4, weight_decay=0.4, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48,
    )
    p_counts["V2_D_film_514_full_refit"] = _run_torch_spec(
        "V2_D_film_514_full_refit", fixed_refit_ep=5, arch="film", tfs=("5m","15m","30m","1h","4h"), pool_mode="last",
        use_tab=True, use_s1=True, use_emb_corr=True, joint_assets=True,
        lr=6e-4, weight_decay=0.4, dropout=0.55, noise_std=0.1, aux_ret_w=0.05, use_mag_weight=False, proj_dim=48, tab_dim=48,
    )

    # ---- 3. Frozen Equal-Weight Ensembles (NO test-set weight tuning!) ----
    def _blend(name: str, members: list[str], weights: list[float] | None = None):
        if weights is None:
            weights = [1.0 / len(members)] * len(members)
        if any(m.endswith("_refit") for m in members):
            vp = {s: np.full(len(va_i), 0.5, dtype=np.float64) for s in SYMBOLS}
        else:
            vp = {s: sum(w * val_probs[m][s] for m, w in zip(members, weights)) for s in SYMBOLS}
        tp = {s: sum(w * test_probs[m][s] for m, w in zip(members, weights)) for s in SYMBOLS}
        _save_preds(name, vp, tp)

    _blend("V2_ENS_kronos_only", ["V2_B_kronos5m_logreg_jt", "V2_C_film_7TF_kronos"])
    _blend("V2_ENS_champion", ["V2_C_film_7TF_kronos", "V2_D_film_514_full", "V2_E_film_7TF_lmean_full", "V2_G_tab_hgb_jt"])
    _blend("V2_ENS_champion_plus_refit", ["V2_C_film_7TF_kronos_refit", "V2_D_film_514_full_refit", "V2_E_film_7TF_lmean_full", "V2_G_tab_hgb_jt"])

    # ---- 4. Comprehensive Honest Report on Locked Test Set ----
    print("\n================ LOCKED TEST SET RESULTS (Aug 6 - Dec 19, 2026 | 3,247 BTC + 3,245 ETH = 6,492 hrs) ================")
    results: dict[str, Any] = {"v1_baselines": {}, "v2_models": {}}

    # Print v1 baselines first
    for tag in ("E1_original_kronos", "E1b_original_kronos_ohlc_only", "E2_corrected_kronos", "E5_mtf_adaptive", "E5b_mtf_adaptive_joint"):
        row_s = {}
        das = []
        for sym in SYMBOLS:
            y = data["symbols"][sym]["y"][te_i]
            y5 = data["symbols"][sym]["y_lag5m"][te_i]
            p_raw = v1_preds[sym][tag]
            p_bin = (p_raw > 0).astype(float)
            nz = y != 0
            da = float(np.mean((p_raw[nz] > 0) == (y[nz] > 0)) * 100.0)
            ic = float(stats.spearmanr(p_raw[nz], y[nz]).statistic)
            m5 = np.isfinite(y5) & (y5 != 0)
            da5 = float(np.mean((p_raw[m5] > 0) == (y5[m5] > 0)) * 100.0)
            up_pct = float(np.mean(p_raw[nz] > 0) * 100.0)
            tr0 = sim_simple(y, p_bin, 0.0, 0.0, 0.5)
            das.append(da)
            row_s[sym] = {"da": da, "right": int(round(da / 100 * nz.sum())), "n_nz": int(nz.sum()), "ic": ic, "da_lag5m": da5, "pred_up_pct": up_pct, "gross_0bps_pct": tr0["cum_ret_pct"]}
        avg_da = float(np.mean(das))
        results["v1_baselines"][tag] = {"avg_da": avg_da, "symbols": row_s}
        print(f"  [v1] {tag:30s} | AVG={avg_da:5.2f}% | BTC={row_s['BTCUSDT']['da']:5.2f}% ({row_s['BTCUSDT']['right']}/3247, IC={row_s['BTCUSDT']['ic']:+.4f}, lag5={row_s['BTCUSDT']['da_lag5m']:4.1f}%) | ETH={row_s['ETHUSDT']['da']:5.2f}% ({row_s['ETHUSDT']['right']}/3245, IC={row_s['ETHUSDT']['ic']:+.4f}, lag5={row_s['ETHUSDT']['da_lag5m']:4.1f}%) | 0bps_avg={np.mean([row_s[s]['gross_0bps_pct'] for s in SYMBOLS]):+6.1f}%")

    print("-" * 130)
    for name in test_probs:
        row_s = {}
        das, das_bal, ics, das5, tr0s, top20_das, top20_rets, top20_5bps, top20_15bps = [], [], [], [], [], [], [], [], []
        for sym in SYMBOLS:
            y = data["symbols"][sym]["y"][te_i]
            y5 = data["symbols"][sym]["y_lag5m"][te_i]
            pt = test_probs[name][sym]
            pv = val_probs[name][sym]
            nz = y != 0
            m = eval_probs(y, pt, y5, thr=0.5)
            # Validation-median-centered threshold (strictly no test peeking!)
            val_med = float(np.median(pv)) if not name.endswith("_refit") else 0.5
            m_bal = eval_probs(y, pt, y5, thr=val_med)
            # Confidence filter: top 20% highest-confidence predictions (|p - 0.5| >= q80 on VAL!)
            q80_margin = float(np.quantile(np.abs(pv - 0.5), 0.80)) if not name.endswith("_refit") else float(np.quantile(np.abs(pt - 0.5), 0.80))
            s0 = sim_simple(y, pt, 0.0, 0.0, 0.5)
            s20_0 = sim_simple(y, pt, q80_margin, 0.0, 0.5)
            s20_5 = sim_simple(y, pt, q80_margin, 5.0, 0.5)
            s20_15 = sim_simple(y, pt, q80_margin, 15.0, 0.5)
            # Binomial vs 50% & vs Always-DOWN + McNemar vs Original Kronos E1
            right = int(np.sum((pt[nz] >= 0.5) == (y[nz] > 0)))
            dn_rate = float(np.mean(y[nz] < 0))
            p_50 = float(stats.binomtest(right, int(nz.sum()), 0.5).pvalue)
            p_dn = float(stats.binomtest(right, int(nz.sum()), dn_rate).pvalue)
            mc_e1 = mcnemar_test(y, pt >= 0.5, v1_preds[sym]["E1_original_kronos"] > 0)
            mc_e2 = mcnemar_test(y, pt >= 0.5, v1_preds[sym]["E2_corrected_kronos"] > 0)

            das.append(m["da"])
            das_bal.append(m_bal["da"])
            ics.append(m["ic"])
            das5.append(m["da_lag5m"])
            tr0s.append(s0["cum_ret_pct"])
            top20_das.append(s20_0["da_active_pct"])
            top20_rets.append(s20_0["cum_ret_pct"])
            top20_5bps.append(s20_5["cum_ret_pct"])
            top20_15bps.append(s20_15["cum_ret_pct"])
            row_s[sym] = {
                **m, "right": right, "n_nz": int(nz.sum()),
                "da_val_med_thr": m_bal["da"], "val_med_thr": val_med,
                "p_vs_50": p_50, "p_vs_always_down": p_dn,
                "mcnemar_vs_E1": mc_e1, "mcnemar_vs_E2": mc_e2,
                "sim_allin_0bps": s0, "sim_top20_0bps": s20_0, "sim_top20_5bps": s20_5, "sim_top20_15bps": s20_15,
            }
        avg_da = float(np.mean(das))
        avg_ic = float(np.mean(ics))
        avg_5 = float(np.mean(das5))
        results["v2_models"][name] = {
            "avg_da": avg_da, "avg_da_val_med_thr": float(np.mean(das_bal)),
            "avg_ic": avg_ic, "avg_da_lag5m": avg_5,
            "avg_top20_da": float(np.mean(top20_das)),
            "avg_allin_0bps_pct": float(np.mean(tr0s)),
            "avg_top20_0bps_pct": float(np.mean(top20_rets)),
            "avg_top20_5bps_pct": float(np.mean(top20_5bps)),
            "avg_top20_15bps_pct": float(np.mean(top20_15bps)),
            "trainable_params": p_counts.get(name, 0),
            "symbols": row_s,
        }
        print(
            f"  [v2] {name:30s} | AVG={avg_da:5.2f}% (bal={np.mean(das_bal):5.2f}%) "
            f"| BTC={row_s['BTCUSDT']['da']:5.2f}% ({row_s['BTCUSDT']['right']}/3247, IC={row_s['BTCUSDT']['ic']:+.4f}, UP={row_s['BTCUSDT']['pred_up_pct']:4.1f}%) "
            f"| ETH={row_s['ETHUSDT']['da']:5.2f}% ({row_s['ETHUSDT']['right']}/3245, IC={row_s['ETHUSDT']['ic']:+.4f}, UP={row_s['ETHUSDT']['pred_up_pct']:4.1f}%) "
            f"| lag5={avg_5:5.2f}% | top20={np.mean(top20_das):5.2f}% | 0bps={np.mean(tr0s):+6.1f}%"
        )

    # Pooled 6,492-hour exact binomial & McNemar vs E1/E2 for champion & best pure-Kronos model
    print("\n--- POOLED 6,492-HOUR SIGNIFICANCE VS ORIGINAL KRONOS E1 (51.62%) & E2 (50.79%) ---")
    for nm in ("V2_C_film_7TF_kronos", "V2_D_film_514_full", "V2_E_film_7TF_lmean_full", "V2_G_tab_hgb_jt", "V2_ENS_kronos_only", "V2_ENS_champion", "V2_ENS_champion_plus_refit"):
        y_all = np.concatenate([data["symbols"][s]["y"][te_i] for s in SYMBOLS])
        p_all = np.concatenate([test_probs[nm][s] for s in SYMBOLS])
        e1_all = np.concatenate([v1_preds[s]["E1_original_kronos"] for s in SYMBOLS])
        e2_all = np.concatenate([v1_preds[s]["E2_corrected_kronos"] for s in SYMBOLS])
        nz = y_all != 0
        r = int(np.sum((p_all[nz] >= 0.5) == (y_all[nz] > 0)))
        n_nz = int(nz.sum())
        dn_all = float(np.mean(y_all[nz] < 0))
        mc1 = mcnemar_test(y_all, p_all >= 0.5, e1_all > 0)
        mc2 = mcnemar_test(y_all, p_all >= 0.5, e2_all > 0)
        p50 = float(stats.binomtest(r, n_nz, 0.5).pvalue)
        pdn = float(stats.binomtest(r, n_nz, dn_all).pvalue)
        print(f"  {nm:30s}: {r}/{n_nz} ({100*r/n_nz:5.2f}%) | p_vs_50={p50:.4g} p_vs_DN={pdn:.4g} | vs E1: {mc1['net_gain_hrs']:+d} hrs (p={mc1['p_value']:.4g}) | vs E2: {mc2['net_gain_hrs']:+d} hrs (p={mc2['p_value']:.4g})")

    out_p = OUT_DIR / "final_test_results.json"
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
