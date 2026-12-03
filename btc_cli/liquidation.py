"""Liquidation cluster estimation from closed OHLCV + public futures OI/ratios. Pure: no I/O."""

from typing import Any

import numpy as np
import pandas as pd

# Standard perpetual futures leverage tiers: (leverage, maintenance_margin_rate, notional_weight)
LEVERAGE_TIERS: tuple[tuple[int, float, float], ...] = (
    (100, 0.004, 0.15),
    (50, 0.005, 0.25),
    (25, 0.005, 0.30),
    (10, 0.005, 0.20),
    (5, 0.005, 0.10),
)


def _atr14(df: pd.DataFrame) -> float:
    """14-period Average True Range from closed OHLCV; falls back to 0.5% of close if short."""
    if len(df) < 2:
        return float(df["close"].iloc[-1]) * 0.005
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    val = float(tr.rolling(min(14, len(df))).mean().iloc[-1])
    return val if np.isfinite(val) and val > 0 else float(df["close"].iloc[-1]) * 0.005


def _merge_series(
    df: pd.DataFrame,
    other: pd.DataFrame | None,
    candidates: tuple[str, ...],
    out_col: str,
) -> pd.DataFrame:
    """Left-join one timestamped futures metric onto OHLCV by `timestamp`."""
    if other is None or other.empty or "timestamp" not in other.columns:
        df[out_col] = np.nan
        return df
    source_col = next((c for c in candidates if c in other.columns), None)
    if source_col is None:
        df[out_col] = np.nan
        return df
    subset = other[["timestamp", source_col]].copy()
    subset["timestamp"] = subset["timestamp"].astype("int64")
    subset[out_col] = subset[source_col].astype(float)
    subset = subset.drop_duplicates(subset=["timestamp"], keep="last")
    return df.merge(subset[["timestamp", out_col]], on="timestamp", how="left")


def _aggregate_clusters(
    items: list[tuple[float, float, int]],
    current_price: float,
    bin_width: float,
    top_n: int,
    min_density: float,
) -> list[dict[str, Any]]:
    """Bucket surviving nodes into ATR-scaled bands and return top-N closest to price."""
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
    clusters: list[dict[str, Any]] = []
    for b_data in buckets.values():
        total = b_data["notional"]
        if total <= 0:
            continue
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
    meaningful = [c for c in clusters if c["density_score"] >= min_density]
    meaningful.sort(key=lambda c: abs(c["distance_pct"]))
    return meaningful[:top_n]


def compute_liquidation_map(
    df_ohlcv: pd.DataFrame,
    df_oi: pd.DataFrame | None,
    df_top_ls: pd.DataFrame | None,
    df_taker: pd.DataFrame | None,
    current_price: float,
    funding_rate: float = 0.0,
    top_n: int = 3,
    min_density: float = 0.10,
    leverage_tiers: tuple[tuple[int, float, float], ...] = LEVERAGE_TIERS,
) -> dict[str, Any]:
    """Model closest unswept leveraged liquidation clusters above and below current price.

    Projects standard leverage tiers from bars with positive Open Interest expansion (`ΔOI > 0`),
    invalidates any cluster breached by subsequent candle highs/lows, and buckets survivors.
    """
    if df_ohlcv.empty:
        raise ValueError("Cannot compute liquidation map from empty OHLCV DataFrame.")
    if current_price <= 0:
        raise ValueError(f"current_price must be positive, found {current_price!r}.")

    df = df_ohlcv.sort_values("timestamp").reset_index(drop=True).copy()
    df["timestamp"] = df["timestamp"].astype("int64")
    df = _merge_series(df, df_oi, ("sumOpenInterestValue", "oi_usd"), "oi_usd")
    df = _merge_series(df, df_top_ls, ("longShortRatio", "ls_ratio"), "ls_ratio")
    df = _merge_series(df, df_taker, ("buySellRatio", "taker_ratio"), "taker_ratio")

    df["ls_ratio"] = df["ls_ratio"].ffill().fillna(1.0)
    df["taker_ratio"] = df["taker_ratio"].ffill().fillna(1.0)
    df["oi_delta_usd"] = df["oi_usd"].diff().fillna(0.0)

    atr = _atr14(df)
    bin_width = max(atr * 0.25, current_price * 0.0005)

    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    oi_deltas = df["oi_delta_usd"].to_numpy(dtype=float)
    ls_ratios = df["ls_ratio"].to_numpy(dtype=float)
    taker_ratios = df["taker_ratio"].to_numpy(dtype=float)

    n = len(df)
    suffix_min_low = np.empty(n, dtype=float)
    suffix_max_high = np.empty(n, dtype=float)
    suffix_min_low[-1] = np.inf
    suffix_max_high[-1] = -np.inf
    for idx in range(n - 2, -1, -1):
        suffix_min_low[idx] = min(suffix_min_low[idx + 1], lows[idx + 1])
        suffix_max_high[idx] = max(suffix_max_high[idx + 1], highs[idx + 1])

    surviving_above: list[tuple[float, float, int]] = []
    surviving_below: list[tuple[float, float, int]] = []

    for i in range(n):
        delta_usd = float(oi_deltas[i])
        if not np.isfinite(delta_usd) or delta_usd <= 0.0:
            continue
        entry = float((highs[i] + lows[i] + 2.0 * closes[i]) / 4.0)
        ls_r = max(float(ls_ratios[i]), 0.0)
        tk_r = max(float(taker_ratios[i]), 0.0)
        ls_share = ls_r / (1.0 + ls_r)
        taker_share = tk_r / (1.0 + tk_r)
        long_share = 0.5 * ls_share + 0.5 * taker_share
        short_share = 1.0 - long_share

        for lev, mmr, weight in leverage_tiers:
            tier_notional = delta_usd * weight
            long_liq = entry * (1.0 - (1.0 / lev) + mmr)
            short_liq = entry * (1.0 + (1.0 / lev) - mmr)

            if 0 < long_liq < current_price and long_share > 0:
                if i == n - 1 or suffix_min_low[i] > long_liq:
                    surviving_below.append((long_liq, tier_notional * long_share, lev))

            if short_liq > current_price and short_share > 0:
                if i == n - 1 or suffix_max_high[i] < short_liq:
                    surviving_above.append((short_liq, tier_notional * short_share, lev))

    closest_above = _aggregate_clusters(surviving_above, current_price, bin_width, top_n, min_density)
    closest_below = _aggregate_clusters(surviving_below, current_price, bin_width, top_n, min_density)

    above_notional = sum(c["est_notional_usd"] for c in closest_above)
    below_notional = sum(c["est_notional_usd"] for c in closest_below)
    asymmetry_ratio = round(above_notional / below_notional, 3) if below_notional > 0 else None

    oi_valid = df["oi_usd"].dropna()
    latest_oi_usd = float(oi_valid.iloc[-1]) if len(oi_valid) >= 1 else 0.0
    prev_oi_usd = float(oi_valid.iloc[-2]) if len(oi_valid) >= 2 else latest_oi_usd
    oi_delta_pct = ((latest_oi_usd - prev_oi_usd) / prev_oi_usd * 100.0) if prev_oi_usd > 0 else 0.0

    return {
        "current_price": round(float(current_price), 2),
        "funding_rate": round(float(funding_rate), 6),
        "bars_used": n,
        "oi_bars_aligned": int(df["oi_usd"].notna().sum()),
        "atr_14": round(atr, 2),
        "bin_width": round(bin_width, 2),
        "latest_oi_usd": round(latest_oi_usd, 0),
        "open_interest_delta_pct": round(oi_delta_pct, 3),
        "long_short_ratio": round(float(df["ls_ratio"].iloc[-1]), 3),
        "taker_buy_sell_ratio": round(float(df["taker_ratio"].iloc[-1]), 3),
        "closest_short_liquidations_above": closest_above,
        "closest_long_liquidations_below": closest_below,
        "asymmetry_ratio": asymmetry_ratio,
    }
