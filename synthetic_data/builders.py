"""Deterministic builders for synthetic 1m/15m/4h candles, exact ticks, and compressed datasets."""

import csv
import gzip
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

TIMEFRAME_MS: dict[str, int] = {
    "1m": 60_000,
    "15m": 900_000,
    "4h": 14_400_000,
}


def resample_ohlcv(candles_1m: list[list], timeframe: str) -> list[list[float]]:
    """Aggregate 1m candles into UTC-aligned 15m or 4h OHLCV bars."""
    if timeframe not in TIMEFRAME_MS:
        raise ValueError(f"Unsupported timeframe: {timeframe!r}")
    if timeframe == "1m":
        return [list(c) for c in candles_1m]
    if not candles_1m:
        return []

    tf_ms = TIMEFRAME_MS[timeframe]
    sorted_1m = sorted(candles_1m, key=lambda r: int(r[0]))
    buckets: list[list[float]] = []
    cur_bucket: int | None = None

    for row in sorted_1m:
        ts_ms = int(row[0])
        bucket_ts = (ts_ms // tf_ms) * tf_ms
        o, h, l, c, v = float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])
        if cur_bucket != bucket_ts:
            cur_bucket = bucket_ts
            buckets.append([bucket_ts, o, h, l, c, v])
        else:
            b = buckets[-1]
            b[2] = max(b[2], h)
            b[3] = min(b[3], l)
            b[4] = c
            b[5] += v
    return buckets


def generate_minute_ticks(
    candle_1m: list,
    *,
    seed: int,
    hit_high_first: bool = True,
    n_ticks: int = 12,
) -> list[dict[str, Any]]:
    """Generate chronological trades inside one 1m bar whose O/H/L/C and volume fit identically."""
    n = max(4, int(n_ticks))
    ts_ms = int(candle_1m[0])
    open_p = float(candle_1m[1])
    high_p = float(candle_1m[2])
    low_p = float(candle_1m[3])
    close_p = float(candle_1m[4])
    volume = max(0.0, float(candle_1m[5]))

    rng = np.random.default_rng(seed)

    # Choose distinct interior indices for high & low anchors preserving hit order.
    if n == 4:
        hi_idx, lo_idx = (1, 2) if hit_high_first else (2, 1)
    else:
        first_anchor = max(1, n // 3)
        second_anchor = min(n - 2, max(first_anchor + 1, (2 * n) // 3))
        hi_idx, lo_idx = (first_anchor, second_anchor) if hit_high_first else (second_anchor, first_anchor)

    anchors: dict[int, float] = {0: open_p, n - 1: close_p}
    # If n == 4, anchors might overwrite; assign explicitly:
    anchors[hi_idx] = high_p
    anchors[lo_idx] = low_p
    # Guarantee open_ and close stay exact if equal extremes aren't overridden
    anchors[0] = open_p
    anchors[n - 1] = close_p

    # Re-ensure high and low exist cleanly when hi_idx/lo_idx are interior (1..n-2)
    sorted_anchor_idx = sorted(anchors)
    prices = [0.0] * n
    for idx, val in anchors.items():
        prices[idx] = val

    for a, b in zip(sorted_anchor_idx, sorted_anchor_idx[1:]):
        pa, pb = prices[a], prices[b]
        span = b - a
        for k in range(a + 1, b):
            frac = (k - a) / span
            mid = pa + frac * (pb - pa)
            jitter = rng.uniform(-0.15, 0.15) * (high_p - low_p)
            prices[k] = float(min(high_p, max(low_p, round(mid + jitter, 6))))

    # Enforce strict O/H/L/C bounds
    prices[0] = open_p
    prices[-1] = close_p
    if high_p > max(prices):
        prices[hi_idx] = high_p
    if low_p < min(prices):
        prices[lo_idx] = low_p

    # Strictly increasing timestamps within [ts_ms, ts_ms + 59_999]
    offsets = sorted(int(x) for x in rng.choice(range(100, 59_900), size=n - 2, replace=False))
    tick_ts = [ts_ms, *(ts_ms + off for off in offsets), ts_ms + 59_900]

    # Partition volume smoothly so sum(qty) matches volume
    weights = rng.uniform(0.4, 1.6, size=n)
    weights = weights / weights.sum()
    qtys = [round(float(volume * w), 6) for w in weights]
    residual = round(volume - sum(qtys[:-1]), 6)
    qtys[-1] = max(0.0, residual)

    ticks: list[dict[str, Any]] = []
    for i in range(n):
        prev_p = prices[i - 1] if i > 0 else open_p
        side = "buy" if prices[i] >= prev_p else "sell"
        ticks.append({
            "timestamp": tick_ts[i],
            "price": float(prices[i]),
            "qty": float(qtys[i]),
            "side": side,
            "id": f"{ts_ms}_{i}",
        })
    return ticks


def _write_gz_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    payload = buf.getvalue().encode("utf-8")
    with open(path, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, mtime=0) as gz:
            gz.write(payload)


def _write_json(path: Path, data: Any) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True)
        f.write("\n")


def _load_liq_gz(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({
                "timestamp": int(row["ts_ms"]),
                "sumOpenInterestValue": float(row["sumOpenInterestValue"]),
                "longShortRatio": float(row["longShortRatio"]),
                "buySellRatio": float(row["buySellRatio"]),
            })
    return rows


def write_dataset(
    out_dir: Path,
    candles_1m: list[list],
    *,
    trades: list[dict[str, Any]] | None = None,
    funding: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
    expected: dict[str, Any] | None = None,
    liq_15m_rows: list[dict[str, Any]] | None = None,
    liq_4h_rows: list[dict[str, Any]] | None = None,
) -> Path:
    """Write a complete reproducible synthetic dataset or scenario folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_gz_csv(
        out_dir / "candles_1m.csv.gz",
        ["ts_ms", "open", "high", "low", "close", "volume"],
        [[int(r[0]), r[1], r[2], r[3], r[4], r[5]] for r in candles_1m],
    )
    if trades is not None:
        _write_gz_csv(
            out_dir / "trades.csv.gz",
            ["ts_ms", "price", "qty", "side", "id"],
            [[int(t["timestamp"]), t["price"], t["qty"], t["side"], t["id"]] for t in trades],
        )
    if funding is not None:
        with open(out_dir / "funding.csv", "w", encoding="utf-8", newline="\n") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["ts_ms", "rate"])
            for row in funding:
                writer.writerow([int(row["timestamp"]), row["fundingRate"]])
    for fname, liq_rows in (("liq_15m.csv.gz", liq_15m_rows), ("liq_4h.csv.gz", liq_4h_rows)):
        if liq_rows is not None:
            sorted_liq = sorted(liq_rows, key=lambda r: int(r["timestamp"] if "timestamp" in r else r["ts_ms"]))
            _write_gz_csv(
                out_dir / fname,
                ["ts_ms", "sumOpenInterestValue", "longShortRatio", "buySellRatio"],
                [
                    [
                        int(r["timestamp"] if "timestamp" in r else r["ts_ms"]),
                        float(r["sumOpenInterestValue"]),
                        float(r["longShortRatio"]),
                        float(r["buySellRatio"]),
                    ]
                    for r in sorted_liq
                ],
            )
    _write_json(out_dir / "events.json", events or [])
    _write_json(out_dir / "meta.json", meta or {})
    if expected is not None:
        _write_json(out_dir / "expected.json", expected)
    return out_dir


def load_dataset(ds_dir: Path) -> dict[str, Any]:
    """Load a synthetic dataset or scenario directory into memory."""
    candles_1m: list[list[float]] = []
    with gzip.open(ds_dir / "candles_1m.csv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            candles_1m.append([
                int(row["ts_ms"]),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
            ])

    trades: list[dict[str, Any]] = []
    trades_path = ds_dir / "trades.csv.gz"
    if trades_path.exists():
        with gzip.open(trades_path, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                trades.append({
                    "timestamp": int(row["ts_ms"]),
                    "price": float(row["price"]),
                    "qty": float(row["qty"]),
                    "side": row["side"],
                    "id": row["id"],
                })

    funding: list[dict[str, Any]] = []
    funding_path = ds_dir / "funding.csv"
    if funding_path.exists():
        with open(funding_path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                funding.append({
                    "timestamp": int(row["ts_ms"]),
                    "fundingRate": float(row["rate"]),
                })

    events = json.loads((ds_dir / "events.json").read_text(encoding="utf-8")) if (ds_dir / "events.json").exists() else []
    meta = json.loads((ds_dir / "meta.json").read_text(encoding="utf-8")) if (ds_dir / "meta.json").exists() else {}
    expected = json.loads((ds_dir / "expected.json").read_text(encoding="utf-8")) if (ds_dir / "expected.json").exists() else None

    return {
        "candles_1m": candles_1m,
        "trades": trades,
        "funding": funding,
        "liq_15m": _load_liq_gz(ds_dir / "liq_15m.csv.gz"),
        "liq_4h": _load_liq_gz(ds_dir / "liq_4h.csv.gz"),
        "events": events,
        "meta": meta,
        "expected": expected,
    }
