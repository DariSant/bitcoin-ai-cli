"""Fetch recent public BTC/USDT:USDT 1m + funding history for Out-of-Sample replay (0 Gemini calls)."""

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_data.builders import write_dataset
from synthetic_data.generate import _regime_spans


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
) -> Path:
    """Download public Binance USDT-M 1m + 8h funding history into a dataset folder (0 API keys)."""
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
    target = out_dir or (REPO_ROOT / "synthetic_data" / "output" / f"real_oos_{days}d")
    meta = {
        "data_source": "REAL_HISTORICAL_OOS",
        "generator": "binanceusdm_public_history",
        "seed": None,
        "symbol": symbol,
        "market_type": "future",
        "n_bars": len(candles_1m),
        "start_utc": datetime.fromtimestamp(candles_1m[0][0] / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
        "end_utc": datetime.fromtimestamp(candles_1m[-1][0] / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
        "regime_spans": classify_historical_regimes(candles_1m),
    }
    return write_dataset(target, candles_1m, trades=[], funding=funding, events=[], meta=meta)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public real historical BTC USDT-M 1m + funding for OOS replay.")
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--symbol", type=str, default="BTC/USDT:USDT")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    out = fetch_real_oos_dataset(days=args.days, out_dir=args.out, symbol=args.symbol)
    print(f"Saved real historical OOS dataset -> {out}")


if __name__ == "__main__":
    main()
