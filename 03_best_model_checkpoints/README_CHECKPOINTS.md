# Checkpoints Guide (`03_best_model_checkpoints/`)

All `.pt` files in this folder are **verified, NaN-free, `strict=True` loadable** PyTorch checkpoints for our best **Kronos-MTF v3** models (trained on `train + val`, `2024-07-01` → `2026-08-06 UTC`, `36,800` BTC+ETH rows; **zero test-set peeking**).

| File | Role | Frozen Backbone | Architecture | Trainable Params | Inputs | Exact `ep` | `pos_weight` | Test AVG / 5m-Lag |
|---|---|---|---|---:|---|---:|---:|---:|
| `V3_S_film_7TF_kronos_refit_seed42.pt` | **Champion Member 1/4** | `Kronos-small` (`24.7M`) | `GatedFiLM` | `192,545` | 7 TFs (`512d`) + 28 `s1stats` | 5 | `0.98543` | `51.65%` / `52.52%` |
| `V3_S_corr_xattn_7TF_full_refit_seed42.pt` | **Champion Member 2/4** | `Kronos-small` (`24.7M`) | `CorrTransformer` | `279,734` | 7 TFs (`512d`) + 164 aux | 4 | `0.98543` | `51.76%` / `52.44%` |
| `V3_B_film_7TF_kronos_refit_seed42.pt` | **Champion Member 3/4** | `Kronos-base` (`102.3M`) | `GatedFiLM` | `302,305` | 7 TFs (`832d`) + 28 `s1stats` | 5 | `0.98543` | `51.93%` / `52.01%` |
| `V3_B_corr_xattn_7TF_full_refit_seed42.pt` | **Champion Member 4/4** | `Kronos-base` (`102.3M`) | `CorrTransformer` | `425,334` | 7 TFs (`832d`) + 164 aux | 4 | `0.98543` | `52.05%` / `52.50%` |
| `V3_S_film_7TF_greedy_refit_seed42.pt` | **Best Single Neural** | `Kronos-small` (`24.7M`) | `GatedFiLM` | `193,917` | 7 TFs (`512d`) + 28 `s1stats` + 28 `greedy1` | 5 | `0.98543` | **`52.22%`** / **`52.69%`** |
| `V3_B_logreg_7TF_refit.pt` | **Best Linear (Top AUC/IC!)** | `Kronos-base` (`102.3M`) | Balanced L2 LogReg | `5,825` | 7 TFs (`832d` × 7 = `5,824d`) | L-BFGS | `0.98543` | **`52.17%`** / **`52.69%`** |

### Important Note on `seed=42` Checkpoints vs Reported 5-Seed Ensemble CSVs
- Per `train_mtf_v3.py`, the 5 neural PyTorch `.pt` files store **`seed=42` weights** (along with exact fitted train+val scalers `tf_sc`, `t_mu`, `t_sd`, architecture hyperparameters, and mean gate/pool weights).
- The exact reported test scores (`52.46%` for `V3_ENS_small_plus_base`, `52.22%` for `V3_S_film_7TF_greedy_refit`) come from **averaging 5 seeds (`42, 123, 2026, 777, 999`)**, archived in `04_results_and_predictions/predictions/`.
- `V3_B_logreg_7TF_refit.pt` is **100% deterministic** (convex GPU L-BFGS) and was reproduced and saved fresh for this package; `verify_package.py` checks its exact match against the original CSV!

### Minimal Python Load Snippet
```python
import sys, torch
sys.path.insert(0, "05_source_code")
from architectures.kronos_mtf_v3 import KronosMTFv3GatedFiLM, KronosMTFv3CorrTransformer

pl = torch.load("03_best_model_checkpoints/V3_S_film_7TF_greedy_refit_seed42.pt", map_location="cpu", weights_only=False)
model = KronosMTFv3GatedFiLM(pl["tf_dims"], n_tab=pl["n_tab"], proj_dim=pl["proj_dim"], tab_dim=pl["tab_dim"])
model.load_state_dict(pl["state_dict"], strict=True)
model.eval()
```
