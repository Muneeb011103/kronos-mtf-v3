# Research Decisions Log

1. **Preserving `D:\Desktop-001\trading webstie 2.0` unchanged (2026-12-21):**
   User explicitly instructed *"do not dstrub anything in that proejct yet only use them keeping tha tporject unchanges"*. Decision: keep it strictly read-only, reuse its Binance endpoint & validation contract in Python, and deliver a standalone modular FastAPI + Next.js integration kit under `D:\kronons ann\research\src\integration\`.

2. **Python environment selection (2026-12-21):**
   - `trading webstie 2.0\venv\` is broken (missing base Python 3.11).
   - Conda `base` (`Python 3.13.13`) has CPU-only PyTorch `2.8.0+cpu`.
   - Conda `unsloth_env` (`Python 3.12.13`) has **PyTorch `2.10.0+cu130` with CUDA enabled on RTX 4060 Laptop GPU (8 GB)**.
   - Decision: use `unsloth_env` and install missing lightweight packages (`scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `einops`, `pytest`, `python-docx`, `reportlab`, `openpyxl`, `statsmodels`) while pinning `pillow==12.2.0` so no existing GPU/ML stack packages are altered.

3. **Kronos repository pinning (2026-12-21):**
   Cloned `https://github.com/shiyu-coder/Kronos` into `research/external/Kronos` (untouched reference) at commit **`67b630e67f6a18c9e9be918d9b4337c960db1e9a`** (`Merge pull request #243`).

4. **HuggingFace cache placement (2026-12-21):**
   Drive `C:` has ~23.6 GB free vs ~76.7 GB on `D:`. All HF model downloads, feature caches, Parquet datasets, and checkpoints are stored on `D:\kronons ann\research\cache\`.

5. **Forecast stride & sample alignment:**
   Let's decide carefully when building datasets: for 5m data over 3+ years (~315k+ candles), running autoregressive `Kronos-small` E1/E2 generation across ALL 47k test bars would take hours; however, evaluating E1/E2/E3/E4/E5/E6 on **identical non-overlapping hourly timestamps** (1 forecast every 12 five-minute bars = **exact 1-hour horizon, zero target overlap!** — ~3,900 test timestamps per symbol!) keeps evaluation **100% IID-clean in target horizon**, matches real hourly trading decisions, makes E1/E2 autoregressive generation (with `sample_count`!) completely feasible on RTX 4060, and ensures ALL models E0–E6 are evaluated on **exact identical test timestamps**!
   Meanwhile, for **training** the compact ANN heads (E3–E6) on frozen Kronos embeddings, we can extract embeddings at a denser stride (e.g., hourly `stride=12` or half-hourly `stride=6` — ~26k–52k training examples across BTC+ETH!) or evaluate validation & test strictly on **non-overlapping hourly decision points** (every top-of-hour `:00` UTC, or `:00`/`:30` — wait, exact `:00` UTC makes 1h/2h/1d boundary closure crisp AND let's also include off-hour timestamps like `:35` in unit tests!). Actually, evaluating at **:00 UTC** means the 1h bar ending at `t` just closed, AND testing `:35 UTC` confirms causal higher-TF alignment works for arbitrary intra-hour timestamps too! Even better, checking `stride=12` starting at `:30` or `:00` — `:00 UTC` matches standard hourly rebalancing and gives ~18k+ train, ~3.9k val, ~3.9k test hourly observations across **3 years** per asset! Let's check exact extraction speed in a GPU pilot before deciding total dataset span and stride!
