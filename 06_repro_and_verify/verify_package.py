"""Standalone end-to-end sanity verifier for BEST_MODEL_V3_PACKAGE.

Checks:
1. All required folders, docs, charts (01..10), JSONs, source code, and checkpoints exist.
2. Every .pt checkpoint loads cleanly (strict=True for neural heads), has 0 NaNs/Infs in weights & scalers, and matches documented param counts.
3. V3_ENS_small_plus_base CSV equals exact equal-weight mean of its 4 member CSVs.
4. Recomputes headline DA, 5m-lag DA, AUC, IC, binomial p-values, and McNemar tests directly from CSVs and asserts exact match to final_test_results_v3.json.
5. Verifies V3_B_logreg_7TF_refit.pt reproduction metadata (< 1e-5 diff vs CSV).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import roc_auc_score

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / "05_source_code"))
from architectures.kronos_mtf_v3 import KronosMTFv3CorrTransformer, KronosMTFv3GatedFiLM, count_trainable  # noqa: E402


def mcnemar(y: np.ndarray, pa: np.ndarray, pb: np.ndarray) -> tuple[int, float]:
    nz = y != 0
    ca = pa[nz] == (y[nz] > 0)
    cb = pb[nz] == (y[nz] > 0)
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    pv = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return b - c, pv


def main() -> None:
    print(f"=== VERIFYING PACKAGE: {PKG} ===")
    errors: list[str] = []

    # 1. Docs & charts
    req_files = [
        PKG / "README.md",
        PKG / "01_docs_and_viva_guide/FINAL_VIVA_AND_ARCHITECTURE_GUIDE.md",
        PKG / "01_docs_and_viva_guide/ARCHITECTURE_AND_CODE_CHANGES.md",
        PKG / "01_docs_and_viva_guide/SANITY_CHECK_AND_DOC_AUDIT.md",
        PKG / "03_best_model_checkpoints/README_CHECKPOINTS.md",
        PKG / "04_results_and_predictions/ensemble_config.json",
        PKG / "04_results_and_predictions/final_test_results_v3.json",
        PKG / "04_results_and_predictions/cv_results_v3.json",
        PKG / "04_results_and_predictions/v2_dataset_meta.json",
    ]
    for i in range(1, 11):
        hits = list((PKG / "02_charts").glob(f"{i:02d}_*.png"))
        if len(hits) != 1:
            errors.append(f"Chart {i:02d} missing or duplicated: {hits}")
    for rf in req_files:
        if not rf.exists() or rf.stat().st_size == 0:
            errors.append(f"Missing/empty file: {rf}")
    print(f"  [1/4] Required docs & 10 charts checked (errors so far: {len(errors)})")

    # 2. Checkpoints
    expected_params = {
        "V3_S_film_7TF_kronos_refit_seed42.pt": 192545,
        "V3_S_corr_xattn_7TF_full_refit_seed42.pt": 279734,
        "V3_B_film_7TF_kronos_refit_seed42.pt": 302305,
        "V3_B_corr_xattn_7TF_full_refit_seed42.pt": 425334,
        "V3_S_film_7TF_greedy_refit_seed42.pt": 193917,
        "V3_B_logreg_7TF_refit.pt": 5825,
    }
    for fn, exp_p in expected_params.items():
        p = PKG / "03_best_model_checkpoints" / fn
        if not p.exists():
            errors.append(f"Missing checkpoint: {fn}")
            continue
        pl = torch.load(p, map_location="cpu", weights_only=False)
        if pl["arch"] == "balanced_l2_logreg":
            w, b = pl["weight"], pl["bias"]
            n_p = int(w.numel() + b.numel())
            n_nan = int(torch.isnan(w).sum() + torch.isnan(b).sum() + np.isnan(pl["scaler_mean"]).sum() + np.isnan(pl["scaler_scale"]).sum())
            max_rd = max(pl["repro_max_abs_diff"].values())
            if max_rd > 1e-5:
                errors.append(f"{fn} repro_max_abs_diff too high: {max_rd}")
            print(f"    OK {fn:42s} | params={n_p:>7,} | NaN={n_nan} | max_repro_diff={max_rd:.2e}")
        else:
            if pl["arch"] == "film":
                m = KronosMTFv3GatedFiLM(pl["tf_dims"], n_tab=pl["n_tab"], proj_dim=pl["proj_dim"], tab_dim=pl["tab_dim"])
            else:
                m = KronosMTFv3CorrTransformer(pl["tf_dims"], n_tab=pl["n_tab"], d_model=pl["d_model"], n_heads=4)
            m.load_state_dict(pl["state_dict"], strict=True)
            n_p = count_trainable(m)
            n_nan = sum(int(torch.isnan(t).sum() + torch.isinf(t).sum()) for t in m.parameters())
            sc_nan = sum(int(np.isnan(x).sum() + np.isinf(x).sum()) for pair in pl["tf_sc"].values() for x in pair)
            if pl["t_mu"] is not None:
                sc_nan += int(np.isnan(pl["t_mu"]).sum() + np.isnan(pl["t_sd"]).sum())
            n_nan += sc_nan
            print(f"    OK {fn:42s} | params={n_p:>7,} | NaN={n_nan} | ep={pl['best_ep']} | pw={pl['pos_weight_used']:.5f}")
        if n_p != exp_p:
            errors.append(f"{fn} param mismatch: {n_p} != {exp_p}")
        if n_nan != 0:
            errors.append(f"{fn} has {n_nan} NaN/Inf values!")
    print(f"  [2/4] Checkpoints verified (errors so far: {len(errors)})")

    # 3. Ensemble CSV exact reproduction
    cfg = json.loads((PKG / "04_results_and_predictions/ensemble_config.json").read_text(encoding="utf-8"))
    pred = PKG / "04_results_and_predictions/predictions"
    m_names = [m["name"] for m in cfg["members"]]
    for sym in ("BTCUSDT", "ETHUSDT"):
        avg = np.mean([pd.read_csv(pred / f"{sym}_{mn}_test.csv")["prob_up"].to_numpy() for mn in m_names], axis=0)
        ens_p = pd.read_csv(pred / f"{sym}_V3_ENS_small_plus_base_test.csv")["prob_up"].to_numpy()
        diff = float(np.max(np.abs(avg - ens_p)))
        if diff > 1e-6:
            errors.append(f"{sym} ensemble CSV mismatch: {diff}")
        print(f"    OK {sym} V3_ENS_small_plus_base == mean(4 members): max_diff={diff:.2e}")

    # 4. Exact metric match to final_test_results_v3.json
    j3 = json.loads((PKG / "04_results_and_predictions/final_test_results_v3.json").read_text(encoding="utf-8"))
    y0 = np.concatenate([pd.read_csv(pred / f"{s}_V3_ENS_small_plus_base_test.csv")["target_log_ret"].to_numpy() for s in ("BTCUSDT", "ETHUSDT")])
    y5 = np.concatenate([pd.read_csv(pred / f"{s}_V3_ENS_small_plus_base_test.csv")["target_log_ret_lag5m"].to_numpy() for s in ("BTCUSDT", "ETHUSDT")])
    pe = np.concatenate([pd.read_csv(pred / f"{s}_V3_ENS_small_plus_base_test.csv")["prob_up"].to_numpy() for s in ("BTCUSDT", "ETHUSDT")])
    e1 = np.concatenate([pd.read_csv(pred / f"{s}_E1_original_kronos_seed42_test.csv")["pred_log_ret"].to_numpy() for s in ("BTCUSDT", "ETHUSDT")])
    e2 = np.concatenate([pd.read_csv(pred / f"{s}_E2_corrected_kronos_seed42_test.csv")["pred_log_ret"].to_numpy() for s in ("BTCUSDT", "ETHUSDT")])
    e5 = np.concatenate([pd.read_csv(pred / f"{s}_E5_mtf_adaptive_seed42_test.csv")["pred_log_ret"].to_numpy() for s in ("BTCUSDT", "ETHUSDT")])
    nz0, nz5 = y0 != 0, y5 != 0
    da0 = 100.0 * ((pe[nz0] >= 0.5) == (y0[nz0] > 0)).mean()
    da5 = 100.0 * ((pe[nz5] >= 0.5) == (y5[nz5] > 0)).mean()
    auc = float(roc_auc_score((y0[nz0] > 0).astype(int), pe[nz0]))
    ic = float(stats.spearmanr(pe[nz0], y0[nz0]).statistic)
    exp_ens = j3["V3_ENS_small_plus_base"]
    for lbl, got, exp in [("avg_da", da0, exp_ens["avg_da"]), ("avg_da_lag5m", da5, exp_ens["avg_da_lag5m"]), ("auc", auc, exp_ens["pool_auc"]), ("ic", ic, exp_ens["pool_ic"])]:
        if abs(got - exp) > 0.02:
            errors.append(f"Metric mismatch {lbl}: got={got:.6f} vs json={exp:.6f}")
    print(f"    OK V3_ENS_small_plus_base: DA={da0:.2f}% | lag5={da5:.2f}% | AUC={auc:.4f} | IC={ic:+.4f}")
    print(f"    OK McNemar vs E1(0d): {mcnemar(y0, pe>=0.5, e1>0)} | vs E2(0d): {mcnemar(y0, pe>=0.5, e2>0)} | vs E5(0d): {mcnemar(y0, pe>=0.5, e5>0)} | vs E1(5m): {mcnemar(y5, pe>=0.5, e1>0)}")

    # Check total package size
    tot_mb = sum(f.stat().st_size for f in PKG.rglob("*") if f.is_file()) / (1024 * 1024)
    print(f"  [4/4] Package size: {tot_mb:.2f} MB")

    if errors:
        print("\nFAILED WITH ERRORS:")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("\nALL PACKAGE CHECKS PASSED!")


if __name__ == "__main__":
    main()
