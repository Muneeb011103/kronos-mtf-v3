# Project Audit — Existing Trading Platform (`MonoTrade` v2.0)

**Audited Path (Read-Only):** `D:\Desktop-001\trading webstie 2.0`
**Research Workspace:** `D:\kronons ann\research`
**Audit Date:** 2026-12-21
**Preservation Policy:** Per explicit user instruction, **zero files** inside `D:\Desktop-001\trading webstie 2.0` were modified, created, or deleted. All research code, data, models, tests, and reports live in `D:\kronons ann\research`.

---

## 1. Executive Summary of Audit

The existing project (`MonoTrade` v2.0) is a full-stack cryptocurrency charting, paper-trading, Pine-script execution, and trade-journaling web platform — **not** an existing machine-learning forecasting system. It contains **no pretrained or trained forecasting model**, **no Python ML training/inference scripts**, **no historical OHLCV datasets stored on disk**, and **no prediction API endpoints**.

However, it contains **well-engineered, credential-free Binance Spot public market-data integrations** that serve as the authoritative reference contract for our research data pipeline and future integration adapter.

## 2. Folder & Technology Inventory

Top-level application directories (excluding agent-tooling scaffolding such as `.agents/`, `.claude/`, `skills/`, `agents/`, `ecc2/`, etc. that coexist in the same folder):

| Directory | Stack / Framework | Purpose |
|---|---|---|
| `backend/` | Node.js (v25.9.0 installed), Express `^4.22.3`, Mongoose `^7.8.14`, dotenv `^16.3.1` | Workspace REST API (`server.js`), MongoDB persistence, Pine Script sandboxed runner, Binance Spot kline fetcher (`barFetcher.js`) |
| `frontend/` | Next.js `16.5.1`, React `19.3.1`, TypeScript `5.9.3`, Tailwind `3.4.17`, klinecharts `10.1.1`, Zustand `4.5.0`, Recharts `3.10.1` | TradingView-style charting UI (`src/`), legacy HTML5 Canvas chart (`public/legacy/`) |
| `auth-portal/` | Separate Express server + Next.js client | Standalone JSON-file-backed authentication portal & market summary cards |
| `journal/` | pnpm monorepo (`apps/web`, `packages/core`, `packages/importers`) | Dedicated trade-journal & broker-sync app with Binance/Coinbase history adapters |
| `research/` | Markdown | Contains only `ecc2-codebase-analysis.md` (unrelated tooling analysis) |
| `venv/` | Broken Python venv | Points to missing `C:\Users\TECH ZONE\AppData\Local\Programs\Python\Python311\python.exe` |

**Note on top-level `.env` / secrets:** `backend/.env` exists on disk and was **NOT read or printed**. All Binance public market-data code uses unauthenticated endpoints (`data-api.binance.vision`, `api.binance.com`).

## 3. Checklist of 15 Phase 1 Audit Questions

| # | Audit Item | Finding | Evidence |
|---|---|---|---|
| 1 | Folders & files | Listed across `backend/`, `frontend/`, `auth-portal/`, `journal/`, `research/` | Directory scan |
| 2 | Languages & frameworks | JavaScript/TypeScript (Node/Express/Next.js/React), MongoDB/Mongoose; no active Python ML code (broken `venv/`) | `backend/package.json`, `frontend/package.json` |
| 3 | Backend architecture | Express API on `127.0.0.1:3000` with workspace session auth, rate limiting (`360/min`), MongoDB models | `backend/server.js` |
| 4 | Frontend architecture | Next.js 16 + `klinecharts` 10.1.1 + Recharts + Zustand; rewrites `/api/*` to backend (`:3000`) and `/journal/*` to `:3010` | `frontend/package.json`, `frontend/next.config.js` |
| 5 | Existing Binance API integration | **YES — 4 implementations**: (a) `backend/services/barFetcher.js` (server REST), (b) `frontend/src/lib/chart/marketData.ts` (client REST + WebSocket hybrid), (c) `frontend/public/legacy/js/BinanceAPI.js` (legacy WS + REST), (d) `journal/apps/web/src/server/market-data/public-crypto.ts` (server REST provider) | All 4 read in full |
| 6 | How market data is collected & stored | Fetched on-demand from Binance public API; **not persisted** to Parquet/CSV/DB (only in-memory chart `DataFeed` / `Map` cache and on-demand Pine snapshots) | `barFetcher.js`, `marketData.ts`, `DataFeed.js` |
| 7 | Existing prediction model | **NONE** (no Kronos, PyTorch, TensorFlow, scikit-learn, LSTM, or Transformer model in app dirs) | Full regex scan across 4 app dirs (50 files matched; zero ML files) |
| 8 | Training & inference scripts | **NONE** | Same scan |
| 9 | Existing datasets | **NONE** (only journal test fixtures CSVs: `hyperliquid-trade-history.csv`, `ninjatrader-copy-trades.csv`) | File tree |
| 10 | Existing evaluation metrics | Trade/journal performance metrics only (`journal/packages/core/src/metrics.ts`, `returns.ts`, `round-trips.ts`) — **no forecasting metrics** | `journal/packages/core/src/` |
| 11 | Prediction API endpoints | **NONE** (`backend/server.js` exposes only `/api/health`, `/api/auth`, `/api/drawings`, `/api/layouts`, `/api/trades`, `/api/journal`, `/api/journal-market`, `/api/strategies`, `/api/scripts`, `/api/backtestruns`) | `backend/server.js#L20-L36` |
| 12 | Frontend prediction display | **NONE** — matches for `forecast`/`predict` in `LeftToolbar.tsx`, `registry.ts`, `customOverlays.ts` are manual **drawing tools** ("Prediction & measurement" category), not ML forecasts | `frontend/src/lib/chart/registry.ts#L50` |
| 13 | Historical OHLCV usage | Yes, for charting, Pine Script execution, and journal fill price verification | `barFetcher.js`, `journalMarketPrices.js`, `pineInputData.js` |
| 14 | Preprocessing / normalization / features | OHLC validation (`high >= low`, `volume >= 0`, finite numbers, dedup by `openTime`, sort ascending); no ML normalization or feature engineering | `barFetcher.js#L21-L34`, `pineInputData.js#L24-L40` |
| 15 | Real model inference vs hardcoded/demo | **Neither** — there is no prediction endpoint at all in the existing app | `backend/server.js` |

## 4. What Works, What Is Missing, What Cannot Be Verified

- **Works and should be preserved:**
  - Public Binance Spot endpoints (`https://data-api.binance.vision` primary, `https://api.binance.com` fallback, WebSocket `wss://data-stream.binance.vision`).
  - Strict candle validation contract (`openTime`, `closeTime`, `open`, `high`, `low`, `close`, `volume`, dedup, ascending sort, finite checks, no API key required).
  - Workspace auth, MongoDB persistence, Pine Script sandboxed runner, charting UI, trade journal.
- **Incomplete / Missing for FYP:**
  - No forecasting model, no Kronos integration, no multi-year Parquet historical archive, no leakage-free dataset builder, no forecasting evaluation metrics, no `/api/predictions` endpoint, no prediction UI panel.
- **Defects / Limitations noticed (read-only observation):**
  - `D:\Desktop-001\trading webstie 2.0\venv\` references a missing Python 3.11 interpreter on another user path (`C:\Users\TECH ZONE\...`).
  - `barFetcher.js` caps pagination at `MAX_BARS = 200000` (less than 2 full years of 5m candles), lacks retry/backoff on transient `429`/`5xx`, does not write Parquet, and does not explicitly strip incomplete/forming candles on `fetchKlines` (whereas `marketData.ts` explicitly sets `closed: true` for all bars except the last).
  - `barFetcher.js#L28` checks `high < low` rather than the stronger `high < max(open, close) || low > min(open, close)` check used in `pineInputData.js#L33`.
- **Cannot be verified (without modifying/starting services):**
  - Runtime status of MongoDB, `backend/.env` values (intentionally unread), live authenticated flows, and runtime UI rendering of the Next.js workspace.
