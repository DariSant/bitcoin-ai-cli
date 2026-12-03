# Liquidation Heatmap Feasibility Study (2026-12-03)

- **Generated:** 2026-12-03 17:42:10 UTC
- **Verdict:** **FEASIBLE ($0 Binance USDT-M + OKX backup verified)**
- **Live Futures Price (`BTC/USDT:USDT`):** `$53,113.60` · **Funding Rate:** `+0.0036%`
- **API Cost:** `$0` (public endpoints only, `0` API keys, `0` Gemini calls)

---

## 1. Public Endpoint Availability & Depth

| Venue | Endpoint | Status | Rows | Coverage | Latency |
|---|---|---|---:|---|---:|
| Binance USDT-M | `ccxt fetch_ohlcv [15m]` | 200 OK | 499 | 2026-11-28 12:45 UTC -> 2026-12-03 17:15 UTC | 1070 ms |
| Binance USDT-M | `ccxt fetch_ohlcv [4h]` | 200 OK | 179 | 2026-11-03 20:00 UTC -> 2026-12-03 12:00 UTC | 244 ms |
| Binance USDT-M | `ccxt fetch_ticker` | 200 OK | 1 | live | 241 ms |
| Binance USDT-M | `ccxt fetch_funding_rate` | 200 OK | 1 | live | 241 ms |
| Binance USDT-M | `ccxt fetch_order_book [100]` | 200 OK | 200 | live L2 | 248 ms |
| Binance USDT-M | `/futures/data/openInterestHist [15m]` | 200 OK | 500 | 2026-11-28 12:45 UTC -> 2026-12-03 17:30 UTC | 282 ms |
| Binance USDT-M | `/futures/data/openInterestHist [4h]` | 200 OK | 180 | 2026-11-03 20:00 UTC -> 2026-12-03 16:00 UTC | 242 ms |
| Binance USDT-M | `/futures/data/topLongShortPositionRatio [15m]` | 200 OK | 500 | 2026-11-28 12:45 UTC -> 2026-12-03 17:30 UTC | 245 ms |
| Binance USDT-M | `/futures/data/topLongShortPositionRatio [4h]` | 200 OK | 180 | 2026-11-03 20:00 UTC -> 2026-12-03 16:00 UTC | 242 ms |
| Binance USDT-M | `/futures/data/globalLongShortAccountRatio [15m]` | 200 OK | 500 | 2026-11-28 12:45 UTC -> 2026-12-03 17:30 UTC | 250 ms |
| Binance USDT-M | `/futures/data/globalLongShortAccountRatio [4h]` | 200 OK | 180 | 2026-11-03 20:00 UTC -> 2026-12-03 16:00 UTC | 249 ms |
| Binance USDT-M | `/futures/data/takerlongshortRatio [15m]` | 200 OK | 500 | 2026-11-28 12:30 UTC -> 2026-12-03 17:15 UTC | 244 ms |
| Binance USDT-M | `/futures/data/takerlongshortRatio [4h]` | 200 OK | 180 | 2026-11-03 16:00 UTC -> 2026-12-03 12:00 UTC | 244 ms |
| OKX Swap | `/api/v5/public/open-interest [live]` | 200 OK | 1 | 2026-12-03 17:42 UTC -> 2026-12-03 17:42 UTC | 295 ms |
| OKX Swap | `/api/v5/rubik/stat/contracts/open-interest-volume [5m]` | 200 OK | 576 | 2026-12-01 17:45 UTC -> 2026-12-03 17:40 UTC | 275 ms |
| OKX Swap | `/api/v5/rubik/stat/contracts/long-short-account-ratio [5m]` | 200 OK | 576 | 2026-12-01 17:45 UTC -> 2026-12-03 17:40 UTC | 271 ms |
| OKX Swap | `/api/v5/rubik/stat/contracts/long-short-account-ratio [1H]` | 200 OK | 720 | 2026-11-03 18:00 UTC -> 2026-12-03 17:00 UTC | 270 ms |

---

## 2. Derived Unswept Liquidation Clusters (Prototype Engine)

### `15m` Timeframe (Short-Term Sweep Map)
- **Closed Bars:** 499 (OI aligned: 499) · **Last Closed Bar:** 2026-12-03 17:15 UTC
- **ATR(14):** `$728.76` · **Bin Width (`0.25 × ATR`):** `$182.19`
- **Latest OI:** `$6,370,326,693` (`-0.574%`) · **Top L/S Ratio:** `1.961` · **Taker B/S Ratio:** `1.1`

| Pool | Cluster Price | Distance | Est. Unswept Notional | Density Score | Dominant Tier |
|---|---:|---:|---:|---:|---:|
| Short Liq (Above) #1 | $55,349.51 | +4.210% | $8,974,109 | 0.17 | 50x |
| Short Liq (Above) #2 | $55,480.24 | +4.456% | $15,814,411 | 0.31 | 25x |
| Short Liq (Above) #3 | $56,077.07 | +5.580% | $15,322,123 | 0.30 | 25x |
| Long Liq (Below) #1 | $52,655.95 | -0.862% | $8,467,581 | 0.24 | 25x |
| Long Liq (Below) #2 | $52,582.78 | -0.999% | $6,100,437 | 0.17 | 25x |
| Long Liq (Below) #3 | $52,315.23 | -1.503% | $23,815,767 | 0.67 | 25x |

### `4h` Timeframe (Macro Liquidity Draw)
- **Closed Bars:** 179 (OI aligned: 179) · **Last Closed Bar:** 2026-12-03 12:00 UTC
- **ATR(14):** `$1,578.99` · **Bin Width (`0.25 × ATR`):** `$394.75`
- **Latest OI:** `$6,181,754,376` (`-4.003%`) · **Top L/S Ratio:** `1.916` · **Taker B/S Ratio:** `0.977`

| Pool | Cluster Price | Distance | Est. Unswept Notional | Density Score | Dominant Tier |
|---|---:|---:|---:|---:|---:|
| Short Liq (Above) #1 | $55,239.50 | +4.003% | $23,572,391 | 0.37 | 25x |
| Short Liq (Above) #2 | $58,441.79 | +10.032% | $15,714,927 | 0.25 | 10x |
| Short Liq (Above) #3 | $60,556.23 | +14.013% | $8,144,903 | 0.13 | 50x |
| Long Liq (Below) #1 | $50,633.73 | -4.669% | $9,786,319 | 0.18 | 5x |
| Long Liq (Below) #2 | $49,567.99 | -6.676% | $26,807,719 | 0.49 | 5x |
| Long Liq (Below) #3 | $49,088.27 | -7.579% | $20,263,494 | 0.37 | 5x |

---

## 3. Observations & Design Notes for Phase 2

1. Binance USDT-M `/futures/data/*` endpoints cap lookback at ~30 days (500 bars for `15m` ≈ 5.2 days; ~180 bars for `4h` ≈ 30 days), which cleanly matches both Observer horizons without pagination overhead.
2. Because exchanges do not expose private position liquidation prices, the local model derives unswept leveraged pools from positive Open Interest expansion (`ΔOI > 0`), weighted by taker & top-trader long/short positioning, and chronologically sweeps levels breached by subsequent candle wicks.
3. OKX public SWAP endpoints (`/api/v5/rubik/stat/contracts/*` supporting `5m`, `1H`, `1D` periods — aggregatable to `15m`/`4h` — plus `/api/v5/public/open-interest`) provide an independent free backup if Binance futures data is unavailable.
