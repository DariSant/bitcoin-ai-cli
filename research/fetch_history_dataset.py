"""Fetch recent public BTC/USDT:USDT 1m + funding history for Out-of-Sample replay (0 Gemini calls)."""

import argparse
from datetime import datetime, timedelta, timezone
import logging
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_data.builders import write_dataset
from synthetic_data.generate import _regime_spans

BINANCE_FAPI_BASE = "https://fapi.binance.com"
BINANCE_LIQ_RETENTION_DAYS = 29
_sleep = time.sleep


def _iso_utc(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z")


def _get_json_with_retries(
    client: httpx.Client,
    url: str,
    params: dict[str, Any],
    what: str,
    max_attempts: int = 4,
) -> Any:
    """GET JSON from public Binance FAPI with backoff retries on 429/5xx/transport errors."""
    for attempt in range(1, max_attempts + 1):
        try:
            resp = client.get(url, params=params, timeout=15.0)
            resp.raise_for_status()
            return resp.json()
        except httpx.TransportError as exc:
            if attempt == max_attempts:
                raise RuntimeError(f"Transport error fetching {what} after {max_attempts} attempts: {exc}") from exc
            wait = 2.0 ** attempt
            logging.warning("Transport error fetching %s (%s); retrying in %.1fs", what, type(exc).__name__, wait)
            _sleep(wait)
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            if code == 429 or code >= 500:
                if attempt == max_attempts:
                    raise RuntimeError(f"HTTP {code} fetching {what} after {max_attempts} attempts") from exc
                retry_after = exc.response.headers.get("Retry-After")
                wait = 2.0 ** attempt
                if retry_after:
                    try:
                        wait = min(30.0, max(1.0, float(retry_after)))
                    except ValueError:
                        pass
                logging.warning("HTTP %s fetching %s; retrying in %.1fs", code, what, wait)
                _sleep(wait)
            else:
                raise RuntimeError(f"HTTP {code} fetching {what}: {exc.response.text}") from exc
    raise AssertionError("unreachable")


_PERIOD_MS = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}


def _paginate_fapi_series(
    client: httpx.Client,
    path: str,
    value_key: str,
    symbol_id: str,
    period: str,
    start_ms: int,
    end_ms: int,
) -> dict[int, float]:
    """Paginate forward across one Binance `/futures/data/*` endpoint in <=500-bar windows."""
    url = f"{BINANCE_FAPI_BASE}{path}"
    step_ms = _PERIOD_MS.get(period, 900_000)
    out: dict[int, float] = {}
    cursor = start_ms
    for _ in range(100):
        if cursor > end_ms:
            break
        chunk_end = min(end_ms, cursor + 499 * step_ms)
        batch = _get_json_with_retries(
            client,
            url,
            {
                "symbol": symbol_id,
                "period": period,
                "limit": 500,
                "startTime": cursor,
                "endTime": chunk_end,
            },
            what=f"Binance {path} [{period}]",
        )
        max_ts = chunk_end
        for row in batch or ():
            ts = int(row["timestamp"])
            if ts > max_ts:
                max_ts = ts
            val = row.get(value_key)
            if start_ms <= ts <= end_ms and val is not None:
                out[ts] = float(val)
        next_cursor = max(chunk_end, max_ts) + 1
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        _sleep(0.1)
    return out


def fetch_binance_liquidation_history(
    symbol_id: str = "BTCUSDT",
    period: str = "15m",
    days: int = 29,
    *,
    client: httpx.Client | None = None,
    now_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Fetch and align Binance OI, top L/S, and taker buy/sell ratio history (clamped to <=29d)."""
    clamped_days = max(0, min(int(days), BINANCE_LIQ_RETENTION_DAYS))
    if clamped_days == 0:
        return []
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else int(now_ms)
    start_ms = end_ms - clamped_days * 86_400_000

    owns_client = client is None
    http_client = client or httpx.Client(headers={"User-Agent": "bitcoin-ai-cli/0.2"})
    try:
        oi_map = _paginate_fapi_series(
            http_client, "/futures/data/openInterestHist", "sumOpenInterestValue", symbol_id, period, start_ms, end_ms
        )
        _sleep(0.1)
        ls_map = _paginate_fapi_series(
            http_client, "/futures/data/topLongShortPositionRatio", "longShortRatio", symbol_id, period, start_ms, end_ms
        )
        _sleep(0.1)
        taker_map = _paginate_fapi_series(
            http_client, "/futures/data/takerlongshortRatio", "buySellRatio", symbol_id, period, start_ms, end_ms
        )
    finally:
        if owns_client:
            http_client.close()

    common_ts = sorted(set(oi_map) & set(ls_map) & set(taker_map))
    return [
        {
            "timestamp": ts,
            "sumOpenInterestValue": oi_map[ts],
            "longShortRatio": ls_map[ts],
            "buySellRatio": taker_map[ts],
        }
        for ts in common_ts
    ]


def classify_historical_regimes(candles_1m: list[list], window_minutes: int = 240) -> list[list[Any]]:
    """Label each 4H historical block by volatility/drift and return compressed RLE regime_spans."""
    if not candles_1m:
        return []
    n = len(candles_1m)
    w = max(15, int(window_minutes))

    block_vols: list[float] = []
    block_rets: list[float] = []
    for start in range(0, n, w):
        chunk = candles_1m[start : min(n, start + w)]
        closes = np.asarray([float(c[4]) for c in chunk], dtype=float)
        if len(closes) >= 2:
            rets = np.diff(np.log(np.maximum(closes, 1e-12)))
            block_vols.append(float(np.std(rets)))
            block_rets.append(float((closes[-1] - closes[0]) / closes[0]))
        else:
            block_vols.append(0.0)
            block_rets.append(0.0)

    nonzero_vols = [v for v in block_vols if v > 0]
    med_vol = statistics.median(nonzero_vols) if nonzero_vols else 0.001

    labels: list[str] = []
    for b_idx, start in enumerate(range(0, n, w)):
        end = min(n, start + w)
        vol = block_vols[b_idx]
        ret = block_rets[b_idx]
        if vol > 1.75 * med_vol:
            lbl = "high_vol_spike"
        elif ret > 0.008:
            lbl = "uptrend"
        elif ret < -0.008:
            lbl = "downtrend"
        else:
            lbl = "chop_range"
        labels.extend([lbl] * (end - start))

    return _regime_spans(labels)


def fetch_real_oos_dataset(
    days: int = 90,
    out_dir: Path | None = None,
    symbol: str = "BTC/USDT:USDT",
    with_liquidation: bool = True,
) -> Path:
    """Download public Binance USDT-M 1m + 8h funding (+ optional 29d liquidation feeds) into a dataset folder."""
    import ccxt

    ex = ccxt.binanceusdm({"timeout": 15_000, "enableRateLimit": True})
    now = datetime.now(timezone.utc)
    end_ms = (int(now.timestamp() * 1000) // 60_000) * 60_000 - 60_000
    start_ms = int((now - timedelta(days=days)).timestamp() * 1000)

    by_ts: dict[int, list[float]] = {}
    cursor = start_ms
    while cursor <= end_ms:
        batch = ex.fetch_ohlcv(symbol, timeframe="1m", since=cursor, limit=1000)
        if not batch:
            break
        for row in batch:
            ts_ms = int(row[0])
            if start_ms <= ts_ms <= end_ms:
                by_ts[ts_ms] = [ts_ms, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])]
        next_cursor = int(batch[-1][0]) + 60_000
        if next_cursor <= cursor or len(batch) < 1000:
            break
        cursor = next_cursor
        time.sleep(0.05)

    candles_1m = [by_ts[t] for t in sorted(by_ts)]
    if not candles_1m:
        raise RuntimeError(f"No 1m candles returned from binanceusdm for {symbol}.")

    funding_by_ts: dict[int, dict[str, Any]] = {}
    f_cursor = start_ms
    while f_cursor <= end_ms:
        rows = ex.fetch_funding_rate_history(symbol, since=f_cursor, limit=1000)
        if not rows:
            break
        for r in rows:
            ts_ms = int(r["timestamp"])
            if start_ms <= ts_ms <= end_ms:
                funding_by_ts[ts_ms] = {"timestamp": ts_ms, "fundingRate": float(r["fundingRate"])}
        next_f = int(rows[-1]["timestamp"]) + 1
        if next_f <= f_cursor or len(rows) < 1000:
            break
        f_cursor = next_f
        time.sleep(0.05)

    funding = [funding_by_ts[t] for t in sorted(funding_by_ts)]

    liq_15m_rows: list[dict[str, Any]] | None = None
    liq_4h_rows: list[dict[str, Any]] | None = None
    liq_start_utc: str | None = None
    liq_end_utc: str | None = None
    if with_liquidation:
        symbol_id = symbol.split(":")[0].replace("/", "")
        liq_days = min(days, BINANCE_LIQ_RETENTION_DAYS)
        liq_15m_rows = fetch_binance_liquidation_history(symbol_id=symbol_id, period="15m", days=liq_days)
        liq_4h_rows = fetch_binance_liquidation_history(symbol_id=symbol_id, period="4h", days=liq_days)
        all_liq_ts = [int(r["timestamp"]) for r in liq_15m_rows] + [int(r["timestamp"]) for r in liq_4h_rows]
        if all_liq_ts:
            liq_start_utc = _iso_utc(min(all_liq_ts))
            liq_end_utc = _iso_utc(max(all_liq_ts))

    target = out_dir or (REPO_ROOT / "synthetic_data" / "output" / f"real_oos_{days}d")
    meta = {
        "data_source": "REAL_HISTORICAL_OOS",
        "generator": "binanceusdm_public_history",
        "seed": None,
        "symbol": symbol,
        "market_type": "future",
        "n_bars": len(candles_1m),
        "start_utc": _iso_utc(candles_1m[0][0]),
        "end_utc": _iso_utc(candles_1m[-1][0]),
        "liquidation_start_utc": liq_start_utc,
        "liquidation_end_utc": liq_end_utc,
        "liq_15m_bars": len(liq_15m_rows) if liq_15m_rows is not None else 0,
        "liq_4h_bars": len(liq_4h_rows) if liq_4h_rows is not None else 0,
        "regime_spans": classify_historical_regimes(candles_1m),
    }
    return write_dataset(
        target,
        candles_1m,
        trades=[],
        funding=funding,
        events=[],
        meta=meta,
        liq_15m_rows=liq_15m_rows,
        liq_4h_rows=liq_4h_rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public real historical BTC USDT-M 1m + funding for OOS replay.")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--symbol", type=str, default="BTC/USDT:USDT")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--with-liquidation",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also fetch up to 29 days of Binance 15m & 4h OI/L-S/taker ratio series.",
    )
    args = parser.parse_args()

    out = fetch_real_oos_dataset(
        days=args.days,
        out_dir=args.out,
        symbol=args.symbol,
        with_liquidation=args.with_liquidation,
    )
    print(f"Saved real historical OOS dataset -> {out}")


if __name__ == "__main__":
    main()
