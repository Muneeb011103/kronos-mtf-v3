# Existing System Architecture (`MonoTrade` v2.0)

**Read-Only Audit Date:** 2026-12-21
**Source:** `D:\Desktop-001\trading webstie 2.0`

## High-Level Topology

```mermaid
flowchart LR
    Browser["Next.js 16 Frontend (:3001)"] -->|"/api/*"| Backend["Express Workspace API (:3000)"]
    Browser -->|"/journal/*"| Journal["Journal Next.js App (:3010)"]
    Browser -->|"REST + WS (public)"| Binance["Binance Spot Public API"]
    Backend --> Mongo["MongoDB (Mongoose)"]
    Backend -->|"REST klines (fallback)"| Binance
    Backend --> Pine["Sandboxed Pine Worker"]
    Journal -->|"REST history"| Binance
```

## Components Inspected

1. **Workspace Backend (`backend/server.js`)**
   - Rate-limited (`/api`, 360 req/min), `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`, `1mb` JSON limit.
   - Routes: `health`, `auth`, `drawings`, `layouts`, `trades`, `journal`, `journal-market`, `strategies`, `scripts` (`POST /api/scripts/run` rate-limited to 20/min/owner), `backtestruns`.
   - Key market-data services:
     - `backend/services/barFetcher.js`: `fetchKlines(symbol, interval, limit)` and `fetchCandleAt(symbol, interval, time)` using `https://data-api.binance.vision` with fallback to `https://api.binance.com`.
     - `backend/services/journalMarketPrices.js`: verifies manual journal fills against Binance Spot candles.
     - `backend/services/pineInputData.js`: validates OHLCV arrays (`high >= max(open, close)`, `low <= min(open, close)`, strictly increasing timestamps) and computes `closeTimeFor(timestamp, interval)`.

2. **Frontend (`frontend/`)**
   - Next.js `16.5.1` + React `19.3.1` + `klinecharts` `10.1.1`.
   - Pages: `/`, `/analytics`, `/backtest`, `/chart-plans`, `/journal-chart`, `/login`, `/notebook`, `/review`.
   - Market-data client: `frontend/src/lib/chart/marketData.ts` implements hybrid WebSocket + REST history/recovery (documented in `LIVE_MARKET_DATA_DELIVERY_DECISION.md`).
   - Legacy client: `frontend/public/legacy/js/BinanceAPI.js` (older `api.binance.com` / `stream.binance.com:9443` client) + `DataFeed.js` (in-memory viewport cache).

3. **Auth Portal (`auth-portal/`)**
   - Isolated standalone Express backend (JSON store `users.json`, no MongoDB) + Next.js client with market summary cards.

4. **Journal App (`journal/`)**
   - pnpm monorepo (`apps/web`, `packages/core`, `packages/importers`) with `public-crypto.ts` provider supporting Binance (`data-api.binance.vision`) and Coinbase (`api.exchange.coinbase.com`).

## Reusable Components & Integration Strategy

Because the user explicitly requested **not to disturb** `D:\Desktop-001\trading webstie 2.0`, our research pipeline:
- Reuses the exact **Binance public market-data contract** (`data-api.binance.vision` primary, `api.binance.com` fallback, OHLCV schema, UTC open/close timestamps, no credentials).
- Places a **standalone, modular FastAPI/Python inference service + Express/Next.js drop-in integration kit** under `D:\kronons ann\research\src\integration\` ready to be wired into `frontend/next.config.js` (e.g., `/api/predictions/*`) and `backend/server.js` whenever the user approves modifying the website.
