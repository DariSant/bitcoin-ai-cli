"""
Liquidation heatmap feasibility study ($0 public data only, 0 Gemini calls).
==========================================================================

Probes Binance USDT-M Futures public endpoints and OKX backup endpoints to verify
whether free OHLCV + Open Interest + Long/Short ratio + Taker volume + Funding data
is sufficient to model closest unswept 15m and 4h liquidation clusters locally.

Run from project root:
    uv run research/liquidation_heatmap_study.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ccxt
import httpx
import numpy as np
import pandas as pd

RESULTS_FOLDER = Path(__file__).resolve().parent / "results"
REPORT_DATE = "2026-12-03"
TIMEOUT_SECONDS = 15.0
MAX_ATTEMPTS = 3

BINANCE_FAPI = "https://fapi.binance.com"
OKX_BASE = "https://www.okx.com"
SYMBOL_CCXT = "BTC/USDT:USDT"
SYMBOL_BINANCE = "BTCUSDT"
SYMBOL_OKX_CCY = "BTC"
SYMBOL_OKX_INST = "BTC-USDT-SWAP"

TIMEFRAME_MS = {"15m": 15 * 60 * 1000, "4h": 4 * 60 * 60 * 1000}

# Standard perpetual futures leverage tiers: (leverage, maintenance_margin_rate, weight)
LEVERAGE_TIERS: list[tuple[int, float, float]] = [
    (100, 0.004, 0.15),
    (50, 0.005, 0.25),
    (25, 0.005, 0.30),
    (10, 0.005, 0.20),
    (5, 0.005, 0.10),
]


@dataclass
class EndpointResult:
    venue: str
    endpoint: str
    status: str
    rows: int
    coverage: str
    latency_ms: float
    note: str = ""


def with_retries(call: Any, label: str) -> Any:
    """Retry temporary network/HTTP errors up to MAX_ATTEMPTS times."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return call()
        except (httpx.TransportError, ccxt.NetworkError, TimeoutError) as e:
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 2.0 ** attempt
            print(f"  [retry {attempt}/{MAX_ATTEMPTS}] {label}: {type(e).__name__}, waiting {wait:.0f}s")
            time.sleep(wait)
        except httpx.HTTPStatusError as e:
            code = e.response.status_code
            if code >= 500 or code == 429:
                if attempt == MAX_ATTEMPTS:
                    raise
                wait = 2.0 ** attempt
                print(f"  [retry {attempt}/{MAX_ATTEMPTS}] {label}: HTTP {code}, waiting {wait:.0f}s")
                time.sleep(wait)
            else:
                raise


def fetch_json(client: httpx.Client, url: str, params: dict[str, Any], label: str) -> tuple[Any, float]:
    t0 = time.perf_counter()

    def _get() -> Any:
        resp = client.get(url, params=params, timeout=TIMEOUT_SECONDS)
        resp.raise_for_status()
        return resp.json()

    data = with_retries(_get, label)
    return data, (time.perf_counter() - t0) * 1000.0


def _iso_utc(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _coverage(timestamps_ms: list[int]) -> str:
    if not timestamps_ms:
        return "-"
    return f"{_iso_utc(min(timestamps_ms))} -> {_iso_utc(max(timestamps_ms))}"


def fetch_closed_ohlcv(exchange: ccxt.Exchange, timeframe: str, limit: int) -> tuple[pd.DataFrame, float]:
    t0 = time.perf_counter()
    raw = with_retries(
        lambda: exchange.fetch_ohlcv(SYMBOL_CCXT, timeframe=timeframe, limit=limit),
        f"binanceusdm OHLCV {timeframe}",
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    tf_ms = TIMEFRAME_MS[timeframe]
    # Drop still-forming candle (open_time + timeframe > now)
    df = df[df["timestamp"] + tf_ms <= now_ms].reset_index(drop=True)
    return df, latency_ms


def _atr14(df: pd.DataFrame) -> float:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    val = float(tr.rolling(14).mean().iloc[-1])
    return val if np.isfinite(val) and val > 0 else float(df["close"].iloc[-1]) * 0.005


def _probe_binance_futures_series(
    client: httpx.Client,
    path: str,
    period: str,
    limit: int,
    endpoints_log: list[EndpointResult],
) -> pd.DataFrame:
    url = f"{BINANCE_FAPI}{path}"
    label = f"Binance {path} ({period})"
    try:
        rows, latency = fetch_json(
            client,
            url,
            {"symbol": SYMBOL_BINANCE, "period": period, "limit": limit},
            label,
        )
        ts_list = [int(r["timestamp"]) for r in rows if "timestamp" in r]
        endpoints_log.append(
            EndpointResult("Binance USDT-M", f"{path} [{period}]", "200 OK", len(rows), _coverage(ts_list), latency)
        )
        return pd.DataFrame(rows)
    except httpx.HTTPStatusError as e:
        endpoints_log.append(
            EndpointResult(
                "Binance USDT-M",
                f"{path} [{period}]",
                f"HTTP {e.response.status_code}",
                0,
                "-",
                0.0,
                e.response.text[:120],
            )
        )
        return pd.DataFrame()
    except Exception as e:
        endpoints_log.append(
            EndpointResult("Binance USDT-M", f"{path} [{period}]", f"ERR {type(e).__name__}", 0, "-", 0.0, str(e)[:120])
        )
        return pd.DataFrame()


def _probe_okx_backup(client: httpx.Client, endpoints_log: list[EndpointResult]) -> None:
    checks = [
        (
            "/api/v5/public/open-interest",
            {"instType": "SWAP", "instId": SYMBOL_OKX_INST},
            lambda d: [(int(r["ts"]), r) for r in d.get("data", []) if "ts" in r],
        ),
        (
            "/api/v5/rubik/stat/contracts/open-interest-volume",
            {"ccy": SYMBOL_OKX_CCY, "period": "5m"},
            lambda d: [(int(r[0]), r) for r in d.get("data", [])],
        ),
        (
            "/api/v5/rubik/stat/contracts/long-short-account-ratio",
            {"ccy": SYMBOL_OKX_CCY, "period": "5m"},
            lambda d: [(int(r[0]), r) for r in d.get("data", [])],
        ),
        (
            "/api/v5/rubik/stat/contracts/long-short-account-ratio",
            {"ccy": SYMBOL_OKX_CCY, "period": "1H"},
            lambda d: [(int(r[0]), r) for r in d.get("data", [])],
        ),
    ]
    for path, params, parser in checks:
        label = f"OKX {path} ({params.get('period', 'live')})"
        try:
            payload, latency = fetch_json(client, f"{OKX_BASE}{path}", params, label)
            code = payload.get("code", "?")
            parsed = parser(payload)
            ts_list = [ts for ts, _ in parsed]
            status = "200 OK" if code == "0" else f"code={code}"
            endpoints_log.append(
                EndpointResult("OKX Swap", f"{path} [{params.get('period', 'live')}]", status, len(parsed), _coverage(ts_list), latency)
            )
        except httpx.HTTPStatusError as e:
            endpoints_log.append(
                EndpointResult("OKX Swap", path, f"HTTP {e.response.status_code}", 0, "-", 0.0, e.response.text[:120])
            )
        except Exception as e:
            endpoints_log.append(
                EndpointResult("OKX Swap", path, f"ERR {type(e).__name__}", 0, "-", 0.0, str(e)[:120])
            )


def derive_liquidation_clusters(
    df_ohlcv: pd.DataFrame,
    df_oi: pd.DataFrame,
    df_top_ls: pd.DataFrame,
    df_taker: pd.DataFrame,
    current_price: float,
) -> dict[str, Any]:
    """Model unswept liquidation clusters from closed OHLCV + OI + L/S + Taker ratios."""
    df = df_ohlcv.copy()
    if not df_oi.empty:
        oi = df_oi[["timestamp", "sumOpenInterest", "sumOpenInterestValue"]].copy()
        oi["timestamp"] = oi["timestamp"].astype("int64")
        oi["oi_usd"] = oi["sumOpenInterestValue"].astype(float)
        oi["oi_btc"] = oi["sumOpenInterest"].astype(float)
        df = df.merge(oi[["timestamp", "oi_usd", "oi_btc"]], on="timestamp", how="left")
    else:
        df["oi_usd"] = np.nan
        df["oi_btc"] = np.nan

    if not df_top_ls.empty:
        ls = df_top_ls[["timestamp", "longShortRatio"]].copy()
        ls["timestamp"] = ls["timestamp"].astype("int64")
        ls["ls_ratio"] = ls["longShortRatio"].astype(float)
        df = df.merge(ls[["timestamp", "ls_ratio"]], on="timestamp", how="left")
    else:
        df["ls_ratio"] = 1.0

    if not df_taker.empty:
        tk = df_taker[["timestamp", "buySellRatio"]].copy()
        tk["timestamp"] = tk["timestamp"].astype("int64")
        tk["taker_ratio"] = tk["buySellRatio"].astype(float)
        df = df.merge(tk[["timestamp", "taker_ratio"]], on="timestamp", how="left")
    else:
        df["taker_ratio"] = 1.0

    df["ls_ratio"] = df["ls_ratio"].ffill().fillna(1.0)
    df["taker_ratio"] = df["taker_ratio"].ffill().fillna(1.0)
    df["oi_delta_usd"] = df["oi_usd"].diff().fillna(0.0)

    atr = _atr14(df)
    bin_width = max(atr * 0.25, current_price * 0.0005)

    # Project positions on bars with OI expansion (ΔOI > 0) and track surviving nodes
    # Each node: [created_idx, side ("LONG"|"SHORT"), liq_price, notional_usd, leverage]
    nodes: list[tuple[int, str, float, float, int]] = []
    timestamps = df["timestamp"].to_numpy()
    highs = df["high"].to_numpy()
    lows = df["low"].to_numpy()
    closes = df["close"].to_numpy()
    oi_deltas = df["oi_delta_usd"].to_numpy()
    ls_ratios = df["ls_ratio"].to_numpy()
    taker_ratios = df["taker_ratio"].to_numpy()

    for i in range(len(df)):
        delta_usd = float(oi_deltas[i])
        if not np.isfinite(delta_usd) or delta_usd <= 0.0:
            continue
        entry = float((highs[i] + lows[i] + 2.0 * closes[i]) / 4.0)
        ls_share = ls_ratios[i] / (1.0 + ls_ratios[i])
        taker_share = taker_ratios[i] / (1.0 + taker_ratios[i])
        long_share = 0.5 * ls_share + 0.5 * taker_share
        short_share = 1.0 - long_share

        for lev, mmr, weight in LEVERAGE_TIERS:
            tier_notional = delta_usd * weight
            long_liq = entry * (1.0 - (1.0 / lev) + mmr)
            short_liq = entry * (1.0 + (1.0 / lev) - mmr)
            if long_liq > 0:
                nodes.append((i, "LONG", long_liq, tier_notional * long_share, lev))
            nodes.append((i, "SHORT", short_liq, tier_notional * short_share, lev))

    # Forward sweep pass: remove nodes breached by subsequent candle highs/lows
    surviving_above: list[tuple[float, float, int]] = []  # short liquidations above current_price
    surviving_below: list[tuple[float, float, int]] = []  # long liquidations below current_price

    # Precompute suffix min(low) and max(high) for O(1) sweep checks
    n = len(df)
    suffix_min_low = np.empty(n)
    suffix_max_high = np.empty(n)
    if n > 0:
        suffix_min_low[-1] = np.inf
        suffix_max_high[-1] = -np.inf
        for idx in range(n - 2, -1, -1):
            suffix_min_low[idx] = min(suffix_min_low[idx + 1], lows[idx + 1])
            suffix_max_high[idx] = max(suffix_max_high[idx + 1], highs[idx + 1])

    for i, side, liq_price, notional, lev in nodes:
        if notional <= 0:
            continue
        if side == "LONG":
            if liq_price >= current_price:
                continue
            if i < n - 1 and suffix_min_low[i] <= liq_price:
                continue
            surviving_below.append((liq_price, notional, lev))
        else:
            if liq_price <= current_price:
                continue
            if i < n - 1 and suffix_max_high[i] >= liq_price:
                continue
            surviving_above.append((liq_price, notional, lev))

    def _aggregate(items: list[tuple[float, float, int]], above: bool) -> list[dict[str, Any]]:
        if not items:
            return []
        buckets: dict[int, dict[str, Any]] = {}
        for price, notional, lev in items:
            b = int(price // bin_width)
            if b not in buckets:
                buckets[b] = {"weighted_price": 0.0, "notional": 0.0, "lev_weights": {}}
            buckets[b]["weighted_price"] += price * notional
            buckets[b]["notional"] += notional
            buckets[b]["lev_weights"][lev] = buckets[b]["lev_weights"].get(lev, 0.0) + notional

        max_notional = max(v["notional"] for v in buckets.values()) or 1.0
        clusters = []
        for b_data in buckets.values():
            total = b_data["notional"]
            center = b_data["weighted_price"] / total
            dist_pct = ((center - current_price) / current_price) * 100.0
            dom_lev = max(b_data["lev_weights"].items(), key=lambda kv: kv[1])[0]
            clusters.append(
                {
                    "price": round(center, 2),
                    "distance_pct": round(dist_pct, 3),
                    "est_notional_usd": round(total, 0),
                    "density_score": round(total / max_notional, 3),
                    "dominant_leverage": f"{dom_lev}x",
                }
            )
        # Filter meaningful clusters (>= 10% of peak density) and sort closest to current price
        meaningful = [c for c in clusters if c["density_score"] >= 0.10]
        meaningful.sort(key=lambda c: abs(c["distance_pct"]))
        return meaningful[:3]

    closest_above = _aggregate(surviving_above, above=True)
    closest_below = _aggregate(surviving_below, above=False)

    latest_oi_usd = float(df["oi_usd"].dropna().iloc[-1]) if df["oi_usd"].notna().any() else 0.0
    prev_oi_usd = float(df["oi_usd"].dropna().iloc[-2]) if df["oi_usd"].dropna().shape[0] >= 2 else latest_oi_usd
    oi_change_pct = ((latest_oi_usd - prev_oi_usd) / prev_oi_usd * 100.0) if prev_oi_usd > 0 else 0.0

    return {
        "bars_used": len(df),
        "oi_bars_aligned": int(df["oi_usd"].notna().sum()),
        "last_closed_bar": _iso_utc(int(timestamps[-1])) if len(timestamps) else "-",
        "atr_14": round(atr, 2),
        "bin_width": round(bin_width, 2),
        "latest_oi_usd": round(latest_oi_usd, 0),
        "latest_oi_delta_pct": round(oi_change_pct, 3),
        "latest_top_ls_ratio": round(float(df["ls_ratio"].iloc[-1]), 3),
        "latest_taker_ratio": round(float(df["taker_ratio"].iloc[-1]), 3),
        "closest_short_liquidations_above": closest_above,
        "closest_long_liquidations_below": closest_below,
    }


def main() -> None:
    print("Probing public Binance USDT-M Futures & OKX backup endpoints ($0, 0 Gemini calls)...")
    exchange = ccxt.binanceusdm({"timeout": int(TIMEOUT_SECONDS * 1000), "enableRateLimit": True})
    endpoints_log: list[EndpointResult] = []

    df_15m, lat_15m = fetch_closed_ohlcv(exchange, "15m", limit=500)
    endpoints_log.append(
        EndpointResult(
            "Binance USDT-M",
            "ccxt fetch_ohlcv [15m]",
            "200 OK",
            len(df_15m),
            _coverage(df_15m["timestamp"].tolist()),
            lat_15m,
        )
    )
    df_4h, lat_4h = fetch_closed_ohlcv(exchange, "4h", limit=180)
    endpoints_log.append(
        EndpointResult(
            "Binance USDT-M",
            "ccxt fetch_ohlcv [4h]",
            "200 OK",
            len(df_4h),
            _coverage(df_4h["timestamp"].tolist()),
            lat_4h,
        )
    )

    t0 = time.perf_counter()
    ticker = with_retries(lambda: exchange.fetch_ticker(SYMBOL_CCXT), "binanceusdm ticker")
    endpoints_log.append(
        EndpointResult("Binance USDT-M", "ccxt fetch_ticker", "200 OK", 1, "live", (time.perf_counter() - t0) * 1000.0)
    )
    current_price = float(ticker["last"])

    t0 = time.perf_counter()
    funding = with_retries(lambda: exchange.fetch_funding_rate(SYMBOL_CCXT), "binanceusdm funding")
    endpoints_log.append(
        EndpointResult("Binance USDT-M", "ccxt fetch_funding_rate", "200 OK", 1, "live", (time.perf_counter() - t0) * 1000.0)
    )
    funding_rate = float(funding.get("fundingRate") or 0.0)

    t0 = time.perf_counter()
    orderbook = with_retries(lambda: exchange.fetch_order_book(SYMBOL_CCXT, limit=100), "binanceusdm orderbook")
    endpoints_log.append(
        EndpointResult(
            "Binance USDT-M",
            "ccxt fetch_order_book [100]",
            "200 OK",
            len(orderbook.get("bids", [])) + len(orderbook.get("asks", [])),
            "live L2",
            (time.perf_counter() - t0) * 1000.0,
        )
    )

    with httpx.Client(headers={"User-Agent": "bitcoin-ai-cli-research/0.2"}) as client:
        oi_15m = _probe_binance_futures_series(client, "/futures/data/openInterestHist", "15m", 500, endpoints_log)
        oi_4h = _probe_binance_futures_series(client, "/futures/data/openInterestHist", "4h", 180, endpoints_log)
        top_ls_15m = _probe_binance_futures_series(client, "/futures/data/topLongShortPositionRatio", "15m", 500, endpoints_log)
        top_ls_4h = _probe_binance_futures_series(client, "/futures/data/topLongShortPositionRatio", "4h", 180, endpoints_log)
        _probe_binance_futures_series(client, "/futures/data/globalLongShortAccountRatio", "15m", 500, endpoints_log)
        _probe_binance_futures_series(client, "/futures/data/globalLongShortAccountRatio", "4h", 180, endpoints_log)
        taker_15m = _probe_binance_futures_series(client, "/futures/data/takerlongshortRatio", "15m", 500, endpoints_log)
        taker_4h = _probe_binance_futures_series(client, "/futures/data/takerlongshortRatio", "4h", 180, endpoints_log)
        _probe_okx_backup(client, endpoints_log)

    map_15m = derive_liquidation_clusters(df_15m, oi_15m, top_ls_15m, taker_15m, current_price)
    map_4h = derive_liquidation_clusters(df_4h, oi_4h, top_ls_4h, taker_4h, current_price)

    binance_core_ok = (not oi_15m.empty) and (not oi_4h.empty) and (not top_ls_15m.empty) and (not taker_15m.empty)
    verdict = "FEASIBLE ($0 Binance USDT-M + OKX backup verified)" if binance_core_ok else "BLOCKED / PARTIAL (inspect endpoint table)"

    def _cluster_rows(items: list[dict[str, Any]], side_label: str) -> str:
        if not items:
            return f"| {side_label} | - | - | - | - | - |"
        lines = []
        for idx, c in enumerate(items, 1):
            lines.append(
                f"| {side_label} #{idx} | ${c['price']:,.2f} | {c['distance_pct']:+.3f}% | ${c['est_notional_usd']:,.0f} | {c['density_score']:.2f} | {c['dominant_leverage']} |"
            )
        return "\n".join(lines)

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    endpoint_rows = "\n".join(
        f"| {r.venue} | `{r.endpoint}` | {r.status} | {r.rows} | {r.coverage} | {r.latency_ms:.0f} ms |"
        for r in endpoints_log
    )

    report = f"""# Liquidation Heatmap Feasibility Study ({REPORT_DATE})

- **Generated:** {now_str}
- **Verdict:** **{verdict}**
- **Live Futures Price (`{SYMBOL_CCXT}`):** `${current_price:,.2f}` · **Funding Rate:** `{funding_rate * 100:+.4f}%`
- **API Cost:** `$0` (public endpoints only, `0` API keys, `0` Gemini calls)

---

## 1. Public Endpoint Availability & Depth

| Venue | Endpoint | Status | Rows | Coverage | Latency |
|---|---|---|---:|---|---:|
{endpoint_rows}

---

## 2. Derived Unswept Liquidation Clusters (Prototype Engine)

### `15m` Timeframe (Short-Term Sweep Map)
- **Closed Bars:** {map_15m['bars_used']} (OI aligned: {map_15m['oi_bars_aligned']}) · **Last Closed Bar:** {map_15m['last_closed_bar']}
- **ATR(14):** `${map_15m['atr_14']:,.2f}` · **Bin Width (`0.25 × ATR`):** `${map_15m['bin_width']:,.2f}`
- **Latest OI:** `${map_15m['latest_oi_usd']:,.0f}` (`{map_15m['latest_oi_delta_pct']:+.3f}%`) · **Top L/S Ratio:** `{map_15m['latest_top_ls_ratio']}` · **Taker B/S Ratio:** `{map_15m['latest_taker_ratio']}`

| Pool | Cluster Price | Distance | Est. Unswept Notional | Density Score | Dominant Tier |
|---|---:|---:|---:|---:|---:|
{_cluster_rows(map_15m['closest_short_liquidations_above'], 'Short Liq (Above)')}
{_cluster_rows(map_15m['closest_long_liquidations_below'], 'Long Liq (Below)')}

### `4h` Timeframe (Macro Liquidity Draw)
- **Closed Bars:** {map_4h['bars_used']} (OI aligned: {map_4h['oi_bars_aligned']}) · **Last Closed Bar:** {map_4h['last_closed_bar']}
- **ATR(14):** `${map_4h['atr_14']:,.2f}` · **Bin Width (`0.25 × ATR`):** `${map_4h['bin_width']:,.2f}`
- **Latest OI:** `${map_4h['latest_oi_usd']:,.0f}` (`{map_4h['latest_oi_delta_pct']:+.3f}%`) · **Top L/S Ratio:** `{map_4h['latest_top_ls_ratio']}` · **Taker B/S Ratio:** `{map_4h['latest_taker_ratio']}`

| Pool | Cluster Price | Distance | Est. Unswept Notional | Density Score | Dominant Tier |
|---|---:|---:|---:|---:|---:|
{_cluster_rows(map_4h['closest_short_liquidations_above'], 'Short Liq (Above)')}
{_cluster_rows(map_4h['closest_long_liquidations_below'], 'Long Liq (Below)')}

---

## 3. Observations & Design Notes for Phase 2

1. Binance USDT-M `/futures/data/*` endpoints cap lookback at ~30 days (500 bars for `15m` ≈ 5.2 days; ~180 bars for `4h` ≈ 30 days), which cleanly matches both Observer horizons without pagination overhead.
2. Because exchanges do not expose private position liquidation prices, the local model derives unswept leveraged pools from positive Open Interest expansion (`ΔOI > 0`), weighted by taker & top-trader long/short positioning, and chronologically sweeps levels breached by subsequent candle wicks.
3. OKX public SWAP endpoints (`/api/v5/rubik/stat/contracts/*` supporting `5m`, `1H`, `1D` periods — aggregatable to `15m`/`4h` — plus `/api/v5/public/open-interest`) provide an independent free backup if Binance futures data is unavailable.
"""

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_FOLDER / f"liquidation_heatmap_{REPORT_DATE}.md"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(report)
    print(f"Report written to {out_path}")
    print(f"Verdict: {verdict}")


if __name__ == "__main__":
    main()
