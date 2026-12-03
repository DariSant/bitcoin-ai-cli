"""Market data from the exchange (public endpoints only, no keys)."""

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any, TypeVar

import ccxt
import httpx
import pandas as pd

from btc_cli import config

T = TypeVar("T")

BINANCE_FAPI_BASE = "https://fapi.binance.com"
OKX_PUBLIC_BASE = "https://www.okx.com"
TIMEFRAME_MS: dict[str, int] = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}

# One exchange object per process: ccxt downloads the market list once per object.
_exchange: ccxt.Exchange | None = None
_futures_exchanges: dict[str, ccxt.Exchange] = {}
# Patched by the tests so retries don't really wait.
_sleep = time.sleep


class MarketDataError(RuntimeError):
    """Market data could not be fetched, after retrying temporary failures."""


def create_exchange() -> ccxt.Exchange:
    """The exchange every command reads from (config.EXCHANGE_ID: Binance spot until the Phase 1 futures item).

    Built once from the config value, so records can't name a different exchange than the one used,
    with a request timeout and ccxt's own rate limiting.
    """
    global _exchange
    if _exchange is None:
        _exchange = getattr(ccxt, config.EXCHANGE_ID)({"timeout": config.EXCHANGE_TIMEOUT_SECONDS * 1000, "enableRateLimit": True})
    return _exchange


def with_retries(call: Callable[[], T], what: str) -> T:
    """Run an exchange call, retrying temporary network errors after 2 s and 4 s (AGENTS.md §5).

    ccxt.NetworkError covers timeouts, rate limits (DDoSProtection) and maintenance. ExchangeError
    (bad symbol, bad request) is never retried. Raises MarketDataError when it gives up.
    """
    attempts = config.EXCHANGE_MAX_ATTEMPTS
    for attempt in range(1, attempts + 1):
        try:
            return call()
        except ccxt.NetworkError as e:
            if attempt == attempts:
                raise MarketDataError(f"Network error fetching {what} after {attempts} attempts: {e}") from e
            wait = 2.0 ** attempt
            logging.warning(f"Network error fetching {what} ({type(e).__name__}); retry {attempt + 1} of {attempts} in {wait:.0f}s")
            _sleep(wait)
        except ccxt.ExchangeError as e:
            raise MarketDataError(f"Exchange error fetching {what}: {e}") from e
    raise AssertionError("unreachable")


def fetch_ohlcv_data(exchange: ccxt.Exchange, symbol: str, timeframe: str) -> pd.DataFrame:
    """
    Fetch OHLCV data for a given symbol and timeframe and return a Pandas DataFrame.
    """
    try:
        ohlcv = with_retries(lambda: exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=config.ANALYSIS_CANDLES), f"{timeframe} candles")
    except MarketDataError:
        raise
    except Exception as e:
        raise RuntimeError(f"Unexpected error fetching data for {timeframe} timeframe: {e}")

    if not ohlcv:
        raise RuntimeError(f"No data returned for {timeframe} timeframe.")

    # Convert to Pandas DataFrame
    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    return df


def fetch_resolution_candles(symbol: str) -> list[list]:
    """Raw 15m candles used to resolve open trades: the last RESOLUTION_CANDLES (100 = 25 hours, known P0 limit).

    Raises MarketDataError if they can't be fetched.
    """
    exchange = create_exchange()
    return with_retries(lambda: exchange.fetch_ohlcv(symbol, timeframe="15m", limit=config.RESOLUTION_CANDLES), "15m candles to check open trades")


# --- v2 USDT-M Futures & Closed-Candle Helpers ---


def filter_closed_candles(df: pd.DataFrame, timeframe: str, now_ms: int | None = None) -> pd.DataFrame:
    """Drop the still-forming last candle (`open_time + timeframe > now`), preventing indicator repaint."""
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    if df.empty:
        return df.copy()
    cutoff_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else now_ms
    tf_ms = TIMEFRAME_MS[timeframe]
    return df[df["timestamp"].astype("int64") + tf_ms <= cutoff_ms].reset_index(drop=True)


def create_futures_exchange(exchange_id: str = "binanceusdm") -> ccxt.Exchange:
    """Cached public ccxt futures client for `exchange_id` with configured timeout and rate limit."""
    if exchange_id not in _futures_exchanges:
        _futures_exchanges[exchange_id] = getattr(ccxt, exchange_id)(
            {"timeout": config.EXCHANGE_TIMEOUT_SECONDS * 1000, "enableRateLimit": True}
        )
    return _futures_exchanges[exchange_id]


def fetch_futures_ohlcv(
    symbol: str = "BTC/USDT:USDT",
    timeframe: str = "15m",
    limit: int = 500,
    exchange_id: str = "binanceusdm",
    now_ms: int | None = None,
) -> pd.DataFrame:
    """Fetch perpetual futures OHLCV and keep closed candles only."""
    exchange = create_futures_exchange(exchange_id)
    ohlcv = with_retries(
        lambda: exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit),
        f"{exchange_id} {timeframe} futures candles",
    )
    if not ohlcv:
        raise MarketDataError(f"No futures OHLCV data returned for {symbol} ({timeframe}).")
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return filter_closed_candles(df, timeframe, now_ms=now_ms)


def fetch_futures_ticker_price(symbol: str = "BTC/USDT:USDT", exchange_id: str = "binanceusdm") -> float:
    """Latest perpetual futures trade price."""
    exchange = create_futures_exchange(exchange_id)
    ticker = with_retries(lambda: exchange.fetch_ticker(symbol), f"{exchange_id} {symbol} ticker")
    last = ticker.get("last")
    if last is None:
        raise MarketDataError(f"Ticker missing 'last' price for {symbol}.")
    return float(last)


def _fetch_http_json_with_retries(
    url: str,
    params: dict[str, Any],
    what: str,
    client: httpx.Client | None = None,
) -> Any:
    """Public GET JSON with EXCHANGE_TIMEOUT_SECONDS and temporary error retries."""
    attempts = config.EXCHANGE_MAX_ATTEMPTS
    owns_client = client is None
    http_client = client or httpx.Client(headers={"User-Agent": "bitcoin-ai-cli/0.2"})
    try:
        for attempt in range(1, attempts + 1):
            try:
                resp = http_client.get(url, params=params, timeout=config.EXCHANGE_TIMEOUT_SECONDS)
                resp.raise_for_status()
                return resp.json()
            except httpx.TransportError as e:
                if attempt == attempts:
                    raise MarketDataError(f"Network error fetching {what} after {attempts} attempts: {e}") from e
                wait = 2.0 ** attempt
                logging.warning(f"Network error fetching {what} ({type(e).__name__}); retry {attempt + 1} of {attempts} in {wait:.0f}s")
                _sleep(wait)
            except httpx.HTTPStatusError as e:
                code = e.response.status_code
                if code >= 500 or code == 429:
                    if attempt == attempts:
                        raise MarketDataError(f"HTTP {code} fetching {what} after {attempts} attempts") from e
                    wait = 2.0 ** attempt
                    logging.warning(f"HTTP {code} fetching {what}; retry {attempt + 1} of {attempts} in {wait:.0f}s")
                    _sleep(wait)
                else:
                    raise MarketDataError(f"HTTP {code} fetching {what}") from e
        raise AssertionError("unreachable")
    finally:
        if owns_client:
            http_client.close()


def fetch_binance_futures_series(
    path: str,
    symbol_id: str = "BTCUSDT",
    period: str = "15m",
    limit: int = 500,
    client: httpx.Client | None = None,
) -> pd.DataFrame:
    """Fetch a public Binance USDT-M `/futures/data/*` time series into a DataFrame."""
    rows = _fetch_http_json_with_retries(
        f"{BINANCE_FAPI_BASE}{path}",
        {"symbol": symbol_id, "period": period, "limit": limit},
        f"Binance {path} [{period}]",
        client=client,
    )
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def fetch_okx_liquidation_fallback(
    ccy: str = "BTC",
    timeframe: str = "15m",
    client: httpx.Client | None = None,
) -> dict[str, pd.DataFrame]:
    """Public OKX SWAP backup endpoints (supports `5m` and `1H`, aggregatable to 15m/4h)."""
    okx_period = "5m" if timeframe == "15m" else "1H"
    oi_payload = _fetch_http_json_with_retries(
        f"{OKX_PUBLIC_BASE}/api/v5/rubik/stat/contracts/open-interest-volume",
        {"ccy": ccy, "period": okx_period},
        f"OKX open-interest-volume [{okx_period}]",
        client=client,
    )
    ls_payload = _fetch_http_json_with_retries(
        f"{OKX_PUBLIC_BASE}/api/v5/rubik/stat/contracts/long-short-account-ratio",
        {"ccy": ccy, "period": okx_period},
        f"OKX long-short-account-ratio [{okx_period}]",
        client=client,
    )
    oi_rows = [
        {"timestamp": int(r[0]), "sumOpenInterest": float(r[1]), "sumOpenInterestValue": float(r[2])}
        for r in oi_payload.get("data", [])
        if len(r) >= 3
    ]
    ls_rows = [
        {"timestamp": int(r[0]), "longShortRatio": float(r[1])}
        for r in ls_payload.get("data", [])
        if len(r) >= 2
    ]
    return {
        "open_interest": pd.DataFrame(oi_rows).sort_values("timestamp").reset_index(drop=True) if oi_rows else pd.DataFrame(),
        "long_short": pd.DataFrame(ls_rows).sort_values("timestamp").reset_index(drop=True) if ls_rows else pd.DataFrame(),
    }


def fetch_liquidation_inputs(
    symbol: str = "BTC/USDT:USDT",
    timeframe: str = "15m",
    limit: int | None = None,
    client: httpx.Client | None = None,
    now_ms: int | None = None,
) -> dict[str, Any]:
    """Fetch closed futures OHLCV + OI + top L/S + taker ratio + funding rate for liquidation modeling."""
    bar_limit = limit if limit is not None else (500 if timeframe == "15m" else 180)
    symbol_id = symbol.split(":")[0].replace("/", "")
    df_ohlcv = fetch_futures_ohlcv(symbol=symbol, timeframe=timeframe, limit=bar_limit, now_ms=now_ms)
    df_oi = fetch_binance_futures_series("/futures/data/openInterestHist", symbol_id=symbol_id, period=timeframe, limit=bar_limit, client=client)
    df_top_ls = fetch_binance_futures_series("/futures/data/topLongShortPositionRatio", symbol_id=symbol_id, period=timeframe, limit=bar_limit, client=client)
    df_taker = fetch_binance_futures_series("/futures/data/takerlongshortRatio", symbol_id=symbol_id, period=timeframe, limit=bar_limit, client=client)

    exchange = create_futures_exchange("binanceusdm")
    funding = with_retries(lambda: exchange.fetch_funding_rate(symbol), f"binanceusdm {symbol} funding rate")
    funding_rate = float(funding.get("fundingRate") or 0.0)
    return {
        "ohlcv": df_ohlcv,
        "oi": df_oi,
        "top_ls": df_top_ls,
        "taker": df_taker,
        "funding_rate": funding_rate,
    }


def fetch_1m_candles_since(
    symbol: str,
    since_ms: int,
    now_ms: int | None = None,
    exchange_id: str | None = None,
) -> list[list]:
    """Paginate closed 1m futures candles from `since_ms` up to `now_ms` (deduplicated & sorted)."""
    ex = create_futures_exchange(exchange_id or config.EXCHANGE_ID)
    cutoff_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else int(now_ms)
    cursor = int(since_ms)
    by_ts: dict[int, list] = {}
    max_pages = 30

    for _ in range(max_pages):
        if cursor > cutoff_ms - 60_000:
            break
        batch = with_retries(
            lambda c=cursor: ex.fetch_ohlcv(symbol, timeframe="1m", since=c, limit=1000),
            f"{symbol} 1m candles",
        )
        if not batch:
            break
        for row in batch:
            ts_ms = int(row[0])
            if ts_ms >= since_ms and ts_ms + 60_000 <= cutoff_ms:
                by_ts[ts_ms] = list(row)
        last_ts = int(batch[-1][0])
        if len(batch) < 1000 or last_ts + 60_000 <= cursor:
            break
        cursor = last_ts + 60_000

    return [by_ts[ts] for ts in sorted(by_ts)]


def fetch_minute_ticks(
    symbol: str,
    minute_open_ms: int,
    exchange_id: str | None = None,
) -> list[dict[str, Any]] | None:
    """Fetch individual trades for `[minute_open_ms, minute_open_ms + 60_000)`, or None if unavailable."""
    ex = create_futures_exchange(exchange_id or config.EXCHANGE_ID)
    end_ms = int(minute_open_ms) + 60_000
    cursor = int(minute_open_ms)
    collected: list[dict[str, Any]] = []
    seen_keys: set[tuple[int, str, float]] = set()
    max_pages = 10

    try:
        for _ in range(max_pages):
            batch = with_retries(
                lambda c=cursor: ex.fetch_trades(symbol, since=c, limit=1000, params={"endTime": end_ms - 1}),
                f"{symbol} ticks @ {minute_open_ms}",
            )
            if not batch:
                break
            for t in batch:
                t_ms = int(t["timestamp"])
                if minute_open_ms <= t_ms < end_ms:
                    key = (t_ms, str(t.get("id", "")), float(t["price"]))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        collected.append({"timestamp": t_ms, "price": float(t["price"]), "id": t.get("id")})
            last_ts = int(batch[-1]["timestamp"])
            if len(batch) < 1000 or last_ts >= end_ms - 1 or last_ts < cursor:
                break
            cursor = last_ts + 1
    except (MarketDataError, AttributeError) as e:
        logging.warning(f"Could not fetch tick data for {symbol} @ {minute_open_ms}: {e}")
        return None

    collected.sort(key=lambda t: (t["timestamp"], str(t.get("id") or "")))
    return collected


def fetch_funding_payments(
    symbol: str,
    start_ms: int,
    end_ms: int,
    exchange_id: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch funding rate history events strictly after `start_ms` up to `end_ms`."""
    ex = create_futures_exchange(exchange_id or config.EXCHANGE_ID)
    try:
        rows = with_retries(
            lambda: ex.fetch_funding_rate_history(symbol, since=int(start_ms), limit=100),
            f"{symbol} funding history",
        )
    except (MarketDataError, AttributeError) as e:
        logging.warning(f"Funding rate history unavailable for {symbol}: {e}")
        return []

    events: list[dict[str, Any]] = []
    for row in rows or ():
        ts_ms = int(row.get("timestamp") or 0)
        if start_ms < ts_ms <= end_ms:
            events.append({"timestamp": ts_ms, "fundingRate": float(row.get("fundingRate") or 0.0)})
    events.sort(key=lambda e: e["timestamp"])
    return events
