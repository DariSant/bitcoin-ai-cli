"""Calibrate market statistics from 1m candles + funding (plus optional public exchange fetch)."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from synthetic_data.builders import resample_ohlcv

PARAMS_DIR = Path(__file__).resolve().parent / "params"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"


def _log_returns(candles: list[list]) -> np.ndarray:
    if len(candles) < 2:
        return np.array([], dtype=float)
    closes = np.asarray([float(c[4]) for c in candles], dtype=float)
    closes = np.maximum(closes, 1e-12)
    return np.diff(np.log(closes))


def _autocorr(arr: np.ndarray, lag: int) -> float:
    if len(arr) <= lag + 2:
        return 0.0
    a = arr[:-lag]
    b = arr[lag:]
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa <= 0 or sb <= 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def measure_statistics(
    candles_1m: list[list],
    funding: list[dict[str, Any]] | None = None,
    *,
    source: str = "binanceusdm",
    symbol: str = "BTC/USDT:USDT",
    date_range: str = "",
) -> dict[str, Any]:
    """Compute empirical volatility, tails, clustering, wick, diurnal, and funding metrics."""
    r1m = _log_returns(candles_1m)
    c15 = resample_ohlcv(candles_1m, "15m")
    c4h = resample_ohlcv(candles_1m, "4h")
    r15m = _log_returns(c15)
    r4h = _log_returns(c4h)

    vol_1m = float(np.std(r1m)) if len(r1m) else 0.0
    vol_15m = float(np.std(r15m)) if len(r15m) else 0.0
    vol_4h = float(np.std(r4h)) if len(r4h) else 0.0

    if len(r1m) > 10 and vol_1m > 0:
        z = (r1m - np.mean(r1m)) / vol_1m
        kurt = float(np.mean(z ** 4) - 3.0)
    else:
        kurt = 0.0

    abs_r = np.abs(r1m)
    ac1 = _autocorr(abs_r, 1)
    ac5 = _autocorr(abs_r, 5)

    vols = np.asarray([float(c[5]) for c in candles_1m[1:]], dtype=float)
    if len(abs_r) == len(vols) and len(abs_r) > 10 and np.std(abs_r) > 0 and np.std(vols) > 0:
        vol_move_corr = float(np.corrcoef(abs_r, np.log1p(np.maximum(vols, 0.0)))[0, 1])
    else:
        vol_move_corr = 0.0

    hour_buckets: list[list[float]] = [[] for _ in range(24)]
    wick_vals: list[float] = []
    for row in candles_1m:
        ts_s = int(row[0]) // 1000
        hr = (ts_s // 3600) % 24
        hour_buckets[hr].append(float(row[5]))
        o, h, l, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
        if c > 0:
            body_hi = max(o, c)
            body_lo = min(o, c)
            wick_vals.append(((h - body_hi) + (body_lo - l)) / c * 100.0)

    hour_means = [float(np.mean(b)) if b else 0.0 for b in hour_buckets]
    overall_mean = float(np.mean([m for m in hour_means if m > 0])) if any(hour_means) else 1.0
    diurnal = [round(m / overall_mean, 4) if overall_mean > 0 else 1.0 for m in hour_means]
    nonzero_d = [d for d in diurnal if d > 0]
    diurnal_ratio = float(max(nonzero_d) / min(nonzero_d)) if nonzero_d else 1.0

    rates = np.asarray([float(f["fundingRate"]) for f in (funding or [])], dtype=float)
    funding_mean = float(np.mean(rates)) if len(rates) else 0.0
    funding_std = float(np.std(rates)) if len(rates) else 0.0

    return {
        "source": source,
        "symbol": symbol,
        "date_range": date_range,
        "bars_1m": len(candles_1m),
        "bars_15m": len(c15),
        "bars_4h": len(c4h),
        "vol_1m_pct": round(vol_1m * 100.0, 5),
        "vol_15m_pct": round(vol_15m * 100.0, 5),
        "vol_4h_pct": round(vol_4h * 100.0, 5),
        "excess_kurtosis": round(kurt, 3),
        "abs_ret_ac1": round(ac1, 4),
        "abs_ret_ac5": round(ac5, 4),
        "vol_move_corr": round(vol_move_corr, 4),
        "diurnal_utc_volume": diurnal,
        "diurnal_ratio": round(diurnal_ratio, 3),
        "median_wick_pct": round(float(np.median(wick_vals)) if wick_vals else 0.0, 5),
        "funding_mean_bps": round(funding_mean * 10_000.0, 4),
        "funding_std_bps": round(funding_std * 10_000.0, 4),
    }


def download_and_calibrate(days: int = 1095, out_path: Path | None = None) -> dict[str, Any]:
    """Download public `binanceusdm` 1m history + funding into Git-ignored cache and measure stats."""
    import ccxt

    ex = ccxt.binanceusdm({"timeout": 15_000, "enableRateLimit": True})
    now = datetime.now(timezone.utc)
    start_ms = int((now - timedelta(days=days)).timestamp() * 1000)
    end_ms = int(now.timestamp() * 1000) - 60_000

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    candles_1m: list[list[float]] = []
    cursor = start_ms
    while cursor < end_ms:
        batch = ex.fetch_ohlcv("BTC/USDT:USDT", timeframe="1m", since=cursor, limit=1000)
        if not batch:
            break
        candles_1m.extend(batch)
        next_cursor = int(batch[-1][0]) + 60_000
        if next_cursor <= cursor or len(batch) < 1000:
            break
        cursor = next_cursor
        time.sleep(0.05)

    funding: list[dict[str, Any]] = []
    f_cursor = start_ms
    while f_cursor < end_ms:
        rows = ex.fetch_funding_rate_history("BTC/USDT:USDT", since=f_cursor, limit=1000)
        if not rows:
            break
        for r in rows:
            funding.append({"timestamp": int(r["timestamp"]), "fundingRate": float(r["fundingRate"])})
        next_f = int(rows[-1]["timestamp"]) + 1
        if next_f <= f_cursor or len(rows) < 1000:
            break
        f_cursor = next_f
        time.sleep(0.05)

    stats = measure_statistics(
        candles_1m,
        funding,
        source="binanceusdm",
        symbol="BTC/USDT:USDT",
        date_range=f"{datetime.fromtimestamp(start_ms / 1000, timezone.utc).date()}..{now.date()}",
    )
    target = out_path or (PARAMS_DIR / "btc_usdtm_calibrated_snapshot.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    return stats
