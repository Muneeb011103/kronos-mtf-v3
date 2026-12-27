# Data Pipeline Analysis

**Read-Only Audit Date:** 2026-12-21

## Existing Website Data Pipeline (Inspected)

The trading website's `backend/services/barFetcher.js` and `frontend/src/lib/chart/marketData.ts` provide a solid Binance Spot REST design:

- **Primary REST host:** `https://data-api.binance.vision/api/v3/klines`
- **Fallback REST host:** `https://api.binance.com/api/v3/klines`
- **Authentication:** None required (public Spot market-data endpoints; zero API secrets).
- **Pagination:** Backward via `endTime = batch[0].time - 1` (up to `limit = 1000` bars/request).
- **Raw Binance Kline Fields Used:** `[openTime, open, high, low, close, volume, closeTime]` (note Binance also returns `quoteAssetVolume`, `numberOfTrades`, `takerBuyBaseAssetVolume`, `takerBuyQuoteAssetVolume` at indices 7–10; `quoteAssetVolume` maps cleanly to Kronos's `amount` column!).
- **Validation Present in `barFetcher.js`:** finite numbers, `time >= 0`, `closeTime >= time`, `volume >= 0`, `high >= low`, dedup by `openTime`, ascending sort.
- **Validation Present in `pineInputData.js`:** stricter OHLC check `high >= max(open, close)` and `low <= min(open, close)`, strictly increasing `openTime`.
- **Completed-candle semantics in `marketData.ts`:** marks all bars except the last bar in a response as `closed: true` (and checks WebSocket `k.x` close flag).

## Gaps Addressed in Our Research Data Pipeline (`research/src/data/`)

| Limitation in `barFetcher.js` | How `research/src/data/collect_binance.py` & `build_datasets.py` Address It |
|---|---|
| `MAX_BARS = 200000` (~1.9 years of 5m) | Unlimited paginated forward/backward collection supporting 3–4 years (315k–420k 5m bars/symbol) |
| No retry/backoff on HTTP `429`/`418`/`5xx` | Exponential backoff + `Retry-After` respect + conservative rate-limit pacing |
| No persistent storage | Saves raw data separately under `research/data/raw/*.parquet` and processed multi-timeframe data under `research/data/processed/*.parquet` |
| Drops `quoteAssetVolume` (field 7) | Preserves `quote_volume` (used as Kronos `amount` feature!) plus `num_trades`, `taker_buy_base_vol`, `taker_buy_quote_vol` |
| Does not strip forming candles in `fetchKlines` | Explicitly drops any candle where `close_time_ms >= download_time_ms` (incomplete candle) |
| No missing-timestamp / discontinuity audit | Emits `collection_report.json` and `data_quality_report.json` without silently interpolating gaps |
| No causal higher-timeframe derivation | Resamples `5m -> 1h, 2h, 1d` on UTC-aligned boundaries, tracking exact `bar_close_time` and requiring `bar_close_time <= forecast_time` |
