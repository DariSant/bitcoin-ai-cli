"""Reproducible synthetic BTC market generators (block bootstrap & calibrated Markov regime)."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from synthetic_data.builders import generate_minute_ticks, load_dataset, write_dataset

GENERATOR_VERSION = "0.3"
PARAMS_FILE = Path(__file__).resolve().parent / "params" / "btc_usdtm_baseline.json"
DEFAULT_START_MS = int(datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)


def _regime_spans(regimes: list[str]) -> list[list[Any]]:
    if not regimes:
        return []
    spans: list[list[Any]] = []
    cur = regimes[0]
    start = 0
    for idx in range(1, len(regimes)):
        if regimes[idx] != cur:
            spans.append([start, idx, cur])
            cur = regimes[idx]
            start = idx
    spans.append([start, len(regimes), cur])
    return spans


def regime_at_bar(regime_spans: list[list[Any]], bar_idx: int) -> str:
    """Lookup regime label for 1m bar index from compressed RLE spans."""
    for start, end, label in regime_spans:
        if start <= bar_idx < end:
            return str(label)
    return "chop_range"


def generate_block_bootstrap(
    source_1m: list[list],
    *,
    seed: int,
    n_bars: int,
    block_minutes: int = 4320,
    start_price: float = 65000.0,
    start_ms: int = DEFAULT_START_MS,
    funding_mean: float = 0.0001,
    funding_std: float = 0.00015,
) -> dict[str, Any]:
    """Build edgeless price paths by block-shuffling relative 1m returns and candle shapes."""
    if len(source_1m) < 20:
        raise ValueError("Need at least 20 source 1m bars for block bootstrap.")

    rng = np.random.default_rng(seed)

    # Extract relative bar shape [open_gap, ret, hi_wick, lo_wick, vol] so prices rebuild seamlessly.
    shapes: list[tuple[float, float, float, float, float]] = []
    for i in range(1, len(source_1m)):
        prev_c = max(float(source_1m[i - 1][4]), 1e-12)
        o, h, l, c, v = (float(source_1m[i][k]) for k in range(1, 6))
        open_gap = (o / prev_c) - 1.0
        ret = (c / prev_c) - 1.0
        body_hi = max(o, c)
        body_lo = min(o, c)
        hi_wick = max(0.0, (h - body_hi) / max(body_hi, 1e-12))
        lo_wick = max(0.0, (body_lo - l) / max(body_lo, 1e-12))
        shapes.append((open_gap, ret, hi_wick, lo_wick, v))

    blk = max(10, min(block_minutes, len(shapes)))
    blocks = [shapes[i : i + blk] for i in range(0, len(shapes) - blk + 1, blk)] or [shapes]

    chosen_shapes: list[tuple[float, float, float, float, float]] = []
    while len(chosen_shapes) < n_bars:
        idx = int(rng.integers(0, len(blocks)))
        chosen_shapes.extend(blocks[idx])
    chosen_shapes = chosen_shapes[:n_bars]

    candles_1m: list[list[float]] = []
    price = float(start_price)
    for i, (open_gap, ret, hi_w, lo_w, vol) in enumerate(chosen_shapes):
        ts_ms = start_ms + i * 60_000
        o = max(0.01, price * (1.0 + open_gap))
        c = max(0.01, price * (1.0 + ret))
        body_hi = max(o, c)
        body_lo = min(o, c)
        h = max(body_hi, body_hi * (1.0 + hi_w))
        l = max(0.01, min(body_lo, body_lo * (1.0 - lo_w)))
        candles_1m.append([ts_ms, round(o, 2), round(h, 2), round(l, 2), round(c, 2), round(vol, 4)])
        price = c

    funding: list[dict[str, Any]] = []
    end_ms = start_ms + n_bars * 60_000
    f_ts = start_ms + 8 * 3_600_000
    while f_ts <= end_ms:
        rate = float(rng.normal(funding_mean, funding_std))
        funding.append({"timestamp": f_ts, "fundingRate": round(rate, 6)})
        f_ts += 8 * 3_600_000

    meta = {
        "generator": "block_bootstrap",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "symbol": "BTC/USDT:USDT",
        "market_type": "future",
        "n_bars": n_bars,
        "block_minutes": blk,
        "start_utc": datetime.fromtimestamp(start_ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
        "end_utc": datetime.fromtimestamp((end_ms - 60_000) / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
    }
    return {"candles_1m": candles_1m, "trades": [], "funding": funding, "events": [], "meta": meta}


def generate_calibrated_regime(
    params: dict[str, Any],
    *,
    seed: int,
    n_bars: int,
    start_price: float = 65000.0,
    start_ms: int = DEFAULT_START_MS,
    inject_events: bool = True,
) -> dict[str, Any]:
    """Generate Student-t + GARCH volatility-clustered 1m candles across Markov market regimes."""
    rng = np.random.default_rng(seed)

    df_t = float(params["student_t_df"])
    t_scale = float(np.sqrt((df_t - 2.0) / df_t))
    base_sigma = float(params["base_sigma_1m"])
    alpha = float(params["garch_alpha"])
    beta = float(params["garch_beta"])
    wick_scale = float(params["wick_scale"])
    base_vol = float(params["base_volume_1m"])
    vol_sens = float(params["volume_move_sensitivity"])
    diurnal = [float(x) for x in params["diurnal_utc_volume"]]
    regime_cfg = params["regimes"]
    transitions = params["regime_transitions"]
    regime_names = list(regime_cfg.keys())

    # Pre-draw random shocks for speed on multi-month runs
    t_shocks = rng.standard_t(df_t, size=n_bars) * t_scale
    reg_rolls = rng.random(size=n_bars)
    next_rolls = rng.random(size=n_bars)
    wick_up_r = rng.exponential(scale=wick_scale, size=n_bars)
    wick_dn_r = rng.exponential(scale=wick_scale, size=n_bars)
    vol_noise = np.exp(rng.normal(0.0, 0.25, size=n_bars))

    cur_regime = "chop_range"
    h_var = (base_sigma * float(regime_cfg[cur_regime]["vol_mult"])) ** 2
    prev_eps = 0.0
    price = float(start_price)

    candles_1m: list[list[float]] = []
    regimes: list[str] = []

    for i in range(n_bars):
        cfg = regime_cfg[cur_regime]
        stay = float(cfg["stay_prob"])
        if reg_rolls[i] > stay:
            probs_map = transitions[cur_regime]
            targets = list(probs_map.keys())
            weights = list(probs_map.values())
            cum = 0.0
            for tgt, w in zip(targets, weights):
                cum += float(w)
                if next_rolls[i] <= cum:
                    cur_regime = tgt
                    break
            else:
                cur_regime = targets[-1]
            cfg = regime_cfg[cur_regime]

        target_sigma = base_sigma * float(cfg["vol_mult"])
        omega = max(1e-14, (1.0 - alpha - beta) * (target_sigma ** 2))
        h_var = omega + alpha * (prev_eps ** 2) + beta * h_var
        sigma_t = float(np.sqrt(max(h_var, 1e-14)))
        eps = sigma_t * float(t_shocks[i])
        eps = max(-0.04, min(0.04, eps))
        ret = float(cfg["drift_1m"]) + eps
        prev_eps = eps

        ts_ms = start_ms + i * 60_000
        hr = ((ts_ms // 1000) // 3600) % 24
        o = price
        c = max(1.0, o * float(np.exp(ret)))
        body_hi = max(o, c)
        body_lo = min(o, c)
        h = body_hi * (1.0 + float(wick_up_r[i]) * sigma_t)
        l = max(1.0, body_lo * (1.0 - float(wick_dn_r[i]) * sigma_t))

        vol_mult = float(cfg["vol_flow_mult"]) * diurnal[hr] * (1.0 + vol_sens * abs(eps) / max(base_sigma, 1e-9))
        volume = base_vol * vol_mult * float(vol_noise[i])

        candles_1m.append([ts_ms, round(o, 2), round(h, 2), round(l, 2), round(c, 2), round(volume, 4)])
        regimes.append(cur_regime)
        price = c

    events: list[dict[str, Any]] = []
    trades: list[dict[str, Any]] = []
    if inject_events and n_bars >= 40_000:
        # 1) Volume drought window (120 minutes) — keeps continuous timestamps, cuts volume/spread to test gate
        drought_start = n_bars // 2 + 500
        for j in range(drought_start, min(n_bars, drought_start + 120)):
            anchor = candles_1m[j][1]
            candles_1m[j][2] = round(anchor * 1.0001, 2)
            candles_1m[j][3] = round(anchor * 0.9999, 2)
            candles_1m[j][4] = anchor
            candles_1m[j][5] = 2.0
        events.append({
            "type": "volume_drought",
            "start_ts_ms": candles_1m[drought_start][0],
            "end_ts_ms": candles_1m[min(n_bars - 1, drought_start + 119)][0],
        })

        # 2) Volatile double-sided flash bar with exact tick sequence
        spike_idx = min(n_bars - 10, (3 * n_bars) // 4)
        bar = candles_1m[spike_idx]
        bar[2] = round(bar[1] * 1.018, 2)
        bar[3] = round(bar[1] * 0.982, 2)
        bar[5] = round(bar[5] * 4.5, 4)
        trades.extend(generate_minute_ticks(bar, seed=seed + 99, hit_high_first=True, n_ticks=16))
        events.append({"type": "flash_wick_with_ticks", "ts_ms": bar[0], "hit_high_first": True})

    funding: list[dict[str, Any]] = []
    f_mean = float(params["funding_mean"])
    f_std = float(params["funding_std"])
    end_ms = start_ms + n_bars * 60_000
    f_ts = start_ms + 8 * 3_600_000
    while f_ts <= end_ms:
        rate = float(rng.normal(f_mean, f_std))
        funding.append({"timestamp": f_ts, "fundingRate": round(rate, 6)})
        f_ts += 8 * 3_600_000

    param_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    meta = {
        "generator": "calibrated_regime",
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "params_hash": param_hash,
        "symbol": params.get("symbol", "BTC/USDT:USDT"),
        "market_type": "future",
        "n_bars": n_bars,
        "start_utc": datetime.fromtimestamp(start_ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
        "end_utc": datetime.fromtimestamp((end_ms - 60_000) / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
        "regime_spans": _regime_spans(regimes),
    }
    return {"candles_1m": candles_1m, "trades": trades, "funding": funding, "events": events, "meta": meta}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible synthetic BTC futures datasets.")
    parser.add_argument("--mode", choices=("calibrated", "bootstrap"), default="calibrated")
    parser.add_argument("--days", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--params", type=Path, default=PARAMS_FILE)
    parser.add_argument("--source", type=Path, help="Source dataset directory when --mode=bootstrap")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    n_bars = args.days * 1440
    params = json.loads(args.params.read_text(encoding="utf-8"))
    if args.mode == "calibrated":
        ds = generate_calibrated_regime(params, seed=args.seed, n_bars=n_bars)
    else:
        if args.source is None:
            raise SystemExit("--source dataset directory is required when --mode=bootstrap")
        src = load_dataset(args.source)
        ds = generate_block_bootstrap(src["candles_1m"], seed=args.seed, n_bars=n_bars)

    write_dataset(
        args.out,
        ds["candles_1m"],
        trades=ds["trades"],
        funding=ds["funding"],
        events=ds["events"],
        meta=ds["meta"],
    )
    print(f"Generated {len(ds['candles_1m'])} 1m bars ({args.mode}, seed={args.seed}) -> {args.out}")


if __name__ == "__main__":
    main()
