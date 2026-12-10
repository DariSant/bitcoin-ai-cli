"""Layer 2 & Layer 3 stratified model evaluation harness with persistent disk cache.

Supports:
  - `--mode dry-run` (default, 0 Gemini calls): exercises exact prompts, schemas, Operator & 1m+tick
    resolution across 4 model tiers so the viability analytics & HTML report can be previewed cleanly.
  - `--mode live` (opt-in only): calls Gemini API respecting persistent cache (`research/eval_cache/`)
    and strict `--max-calls` quota ceiling. Never invoked by `pytest`.
  - `--no-liquidation`: runs 2-subagent baseline (Technical + Volume/Liquidity, skipping Subagent 3).
  - `--compare-no-liq <p1> --compare-with-liq <p2>`: computes A/B comparison & flip attribution JSON.
"""

import argparse
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import dotenv
from google.genai import errors
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from btc_cli import agents, config, ledger, liquidation, trade_operator
from btc_cli.indicators import calculate_indicators, compute_rvol, evaluate_activity_gate, with_live_price
from synthetic_data.builders import load_dataset, resample_ohlcv
from synthetic_data.generate import regime_at_bar

_FAIL_STREAK: dict[str, int] = {}

CACHE_DIR = REPO_ROOT / "research" / "eval_cache"
TF_15M_MS = 900_000
TF_4H_MS = 14_400_000
DAY_MS = 86_400_000
LIVE_CALL_PACE_SECONDS = 1.5
MAX_CONSECUTIVE_TIER3_OUTAGES = 2

TIER3_PRIMARY = "gemini-3.5-flash-lite"
TIER3_FALLBACK = "gemini-3.1-flash-lite"

BAKEOFF_TIERS: tuple[tuple[str, str], ...] = (
    ("tier_0", "gemini-4-hydrogen"),
    ("tier_1", "gemini-3.8-flash"),
    ("tier_2", "gemini-3.6-flash"),
    ("tier_3_wide", TIER3_PRIMARY),
)


class ModelQuotaError(Exception):
    """Raised when a Gemini model's quota is exhausted or the model is unavailable (404)."""


def _synth_oi_df(df_ohlcv: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    oi = 1_200_000_000.0
    rows = []
    for _, row in df_ohlcv.iterrows():
        delta = (float(row["close"]) - float(row["open"])) / max(float(row["open"]), 1.0)
        oi = max(200_000_000.0, oi * (1.0 + 0.6 * abs(delta) + rng.gauss(0.0, 0.002)))
        rows.append({"timestamp": int(row["timestamp"]), "sumOpenInterestValue": round(oi, 2)})
    return pd.DataFrame(rows)


def _synth_ratio_df(df_ohlcv: pd.DataFrame, col: str, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _, row in df_ohlcv.iterrows():
        ret = (float(row["close"]) - float(row["open"])) / max(float(row["open"]), 1.0)
        ratio = max(0.55, min(1.85, 1.05 + ret * 18.0 + rng.gauss(0.0, 0.08)))
        rows.append({"timestamp": int(row["timestamp"]), col: round(ratio, 4)})
    return pd.DataFrame(rows)


def _prepare_liq_series(raw: Any) -> tuple[list[dict[str, Any]], list[int]]:
    if raw is None:
        return [], []
    if isinstance(raw, pd.DataFrame):
        if raw.empty:
            return [], []
        rows = raw.to_dict("records")
    else:
        rows = list(raw)
    if not rows:
        return [], []
    sorted_rows = sorted(rows, key=lambda r: int(r["timestamp"]))
    return sorted_rows, [int(r["timestamp"]) for r in sorted_rows]


def _slice_liq_df(
    rows: list[dict[str, Any]],
    ts_list: list[int],
    t_ms: int,
    tail_n: int,
    tf_ms: int,
) -> pd.DataFrame | None:
    if not rows or t_ms < ts_list[0] or t_ms > ts_list[-1] + tf_ms:
        return None
    end_idx = bisect_right(ts_list, t_ms)
    sliced = rows[max(0, end_idx - tail_n) : end_idx]
    if len(sliced) < 2:
        return None
    return pd.DataFrame(sliced)


def _stratified_sample(
    buckets_map: dict[str, list[dict[str, Any]]],
    target_count: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    if target_count <= 0 or not buckets_map:
        return []
    keys = sorted(buckets_map)
    per_reg = max(1, target_count // len(keys))
    chosen: list[dict[str, Any]] = []
    chosen_ts: set[int] = set()
    for k in keys:
        pool = buckets_map[k]
        picked = rng.sample(pool, per_reg) if len(pool) > per_reg else list(pool)
        for item in picked:
            chosen.append(item)
            chosen_ts.add(item["t_ms"])

    if len(chosen) > target_count:
        chosen = rng.sample(chosen, target_count)
    elif len(chosen) < target_count:
        leftovers = [item for k in keys for item in buckets_map[k] if item["t_ms"] not in chosen_ts]
        if leftovers:
            chosen.extend(rng.sample(leftovers, min(target_count - len(chosen), len(leftovers))))
    return chosen


def build_stratified_panel(
    dataset: dict[str, Any],
    *,
    count: int = 40,
    cadence_minutes: int = 120,
    seed: int = 42,
    only_last_days: int | None = None,
    split_recent_days: int | None = None,
    exact_timestamps: list[int] | None = None,
) -> list[dict[str, Any]]:
    """Sample balanced Activity-Gate-passing decision states across market regimes."""
    candles_1m = sorted(dataset["candles_1m"], key=lambda r: int(r[0]))
    bars_15m = resample_ohlcv(candles_1m, "15m")
    bars_4h = resample_ohlcv(candles_1m, "4h")

    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    df_15m_all = pd.DataFrame(bars_15m, columns=cols)
    df_4h_all = pd.DataFrame(bars_4h, columns=cols)
    end_15m = [int(r[0]) + TF_15M_MS for r in bars_15m]
    end_4h = [int(r[0]) + TF_4H_MS for r in bars_4h]
    ts_1m = [int(r[0]) for r in candles_1m]
    max_1m_ms = ts_1m[-1]
    regime_spans = dataset.get("meta", {}).get("regime_spans") or []

    ticks_by_minute: dict[int, list[dict[str, Any]]] = {}
    for t in dataset.get("trades") or ():
        m_open = (int(t["timestamp"]) // 60_000) * 60_000
        ticks_by_minute.setdefault(m_open, []).append(t)

    funding_all = sorted(dataset.get("funding") or [], key=lambda f: int(f["timestamp"]))
    funding_ts = [int(f["timestamp"]) for f in funding_all]
    liq15_rows, liq15_ts = _prepare_liq_series(dataset.get("liq_15m"))
    liq4h_rows, liq4h_ts = _prepare_liq_series(dataset.get("liq_4h"))

    def _snapshot_at(t_ms: int) -> dict[str, Any] | None:
        e4 = bisect_right(end_4h, t_ms)
        e15 = bisect_right(end_15m, t_ms)
        s4h = df_4h_all.iloc[max(0, e4 - config.ANALYSIS_CANDLES) : e4]
        s15m = df_15m_all.iloc[max(0, e15 - config.ANALYSIS_CANDLES) : e15]
        if len(s4h) < 150 or len(s15m) < 150:
            return None
        d4h = calculate_indicators(s4h, "4h")
        d15m = calculate_indicators(s15m, "15m")
        bar_idx = max(0, bisect_right(ts_1m, t_ms) - 1)
        regime = regime_at_bar(regime_spans, bar_idx) if regime_spans else "unknown"
        return {
            "t_ms": t_ms,
            "regime": regime,
            "d4h": d4h,
            "d15m": d15m,
            "s4h": s4h.tail(180),
            "s15m": s15m.tail(500),
        }

    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []

    if exact_timestamps is not None:
        target_ts = list(dict.fromkeys(int(t) for t in exact_timestamps))
        if only_last_days is not None:
            cutoff_ms = max_1m_ms - int(only_last_days) * DAY_MS
            target_ts = [t for t in target_ts if t >= cutoff_ms]
        for t_ms in target_ts:
            item = _snapshot_at(t_ms)
            if item is not None:
                chosen.append(item)
        if not chosen:
            raise ValueError("No valid snapshots found for exact_timestamps.")
    else:
        warmup_idx = min(len(bars_4h) - 1, 160)
        start_ms = end_4h[warmup_idx - 1]
        if only_last_days is not None:
            start_ms = max(start_ms, max_1m_ms - int(only_last_days) * DAY_MS)
        end_ms = max_1m_ms - (config.MAX_HOLD_HOURS + 1) * 3_600_000
        step_ms = cadence_minutes * 60_000

        buckets: dict[str, list[dict[str, Any]]] = {}
        for t_ms in range(start_ms, end_ms, step_ms):
            e4 = bisect_right(end_4h, t_ms)
            e15 = bisect_right(end_15m, t_ms)
            s4h = df_4h_all.iloc[max(0, e4 - config.ANALYSIS_CANDLES) : e4]
            s15m = df_15m_all.iloc[max(0, e15 - config.ANALYSIS_CANDLES) : e15]
            if len(s4h) < 150 or len(s15m) < 150:
                continue

            d4h = calculate_indicators(s4h, "4h")
            d15m = calculate_indicators(s15m, "15m")
            gate = evaluate_activity_gate(d4h, d15m, compute_rvol(s15m))
            if not gate.passed:
                continue

            bar_idx = max(0, bisect_right(ts_1m, t_ms) - 1)
            regime = regime_at_bar(regime_spans, bar_idx) if regime_spans else "unknown"
            buckets.setdefault(regime, []).append({
                "t_ms": t_ms,
                "regime": regime,
                "d4h": d4h,
                "d15m": d15m,
                "s4h": s4h.tail(180),
                "s15m": s15m.tail(500),
            })

        if not buckets:
            raise ValueError("No Activity-Gate-passing snapshots found in dataset.")

        if split_recent_days is not None:
            recent_cutoff_ms = max_1m_ms - int(split_recent_days) * DAY_MS
            recent_buckets: dict[str, list[dict[str, Any]]] = {}
            older_buckets: dict[str, list[dict[str, Any]]] = {}
            for reg, items in buckets.items():
                rec_items = [it for it in items if it["t_ms"] >= recent_cutoff_ms]
                old_items = [it for it in items if it["t_ms"] < recent_cutoff_ms]
                if rec_items:
                    recent_buckets[reg] = rec_items
                if old_items:
                    older_buckets[reg] = old_items

            recent_target = count - count // 2
            older_target = count // 2
            recent_chosen = _stratified_sample(recent_buckets, recent_target, rng)
            older_chosen = _stratified_sample(older_buckets, older_target, rng)

            # Top up if one half had fewer eligible snapshots than its quota, keeping recent snapshots FIRST.
            if len(recent_chosen) + len(older_chosen) < count:
                used_ts = {it["t_ms"] for it in recent_chosen} | {it["t_ms"] for it in older_chosen}
                extra_rec = [it for items in recent_buckets.values() for it in items if it["t_ms"] not in used_ts]
                extra_old = [it for items in older_buckets.values() for it in items if it["t_ms"] not in used_ts]
                need = count - (len(recent_chosen) + len(older_chosen))
                if extra_rec:
                    take = rng.sample(extra_rec, min(need, len(extra_rec)))
                    recent_chosen.extend(take)
                    need -= len(take)
                if need > 0 and extra_old:
                    older_chosen.extend(rng.sample(extra_old, min(need, len(extra_old))))

            recent_chosen.sort(key=lambda x: x["t_ms"])
            older_chosen.sort(key=lambda x: x["t_ms"])
            chosen = recent_chosen + older_chosen
        else:
            chosen = sorted(_stratified_sample(buckets, count, rng), key=lambda x: x["t_ms"])

    panel: list[dict[str, Any]] = []
    for idx, item in enumerate(chosen):
        t_ms = item["t_ms"]
        price = float(item["d15m"]["price"])
        f_idx = bisect_right(funding_ts, t_ms)
        funding_rate = float(funding_all[f_idx - 1]["fundingRate"]) if f_idx > 0 else 0.0001

        df_liq_15m = _slice_liq_df(liq15_rows, liq15_ts, t_ms, 500, TF_15M_MS)
        df_liq_4h = _slice_liq_df(liq4h_rows, liq4h_ts, t_ms, 180, TF_4H_MS)
        if df_liq_15m is not None and df_liq_4h is not None:
            liq_15m = liquidation.compute_liquidation_map(
                item["s15m"], df_liq_15m, df_liq_15m, df_liq_15m, price, funding_rate=funding_rate,
            )
            liq_4h = liquidation.compute_liquidation_map(
                item["s4h"], df_liq_4h, df_liq_4h, df_liq_4h, price, funding_rate=funding_rate,
            )
            liq_source = "REAL_BINANCE_FAPI"
        else:
            liq_15m = liquidation.compute_liquidation_map(
                item["s15m"],
                _synth_oi_df(item["s15m"], seed + idx),
                _synth_ratio_df(item["s15m"], "longShortRatio", seed + idx + 1000),
                _synth_ratio_df(item["s15m"], "buySellRatio", seed + idx + 2000),
                price,
                funding_rate=funding_rate,
            )
            liq_4h = liquidation.compute_liquidation_map(
                item["s4h"],
                _synth_oi_df(item["s4h"], seed + idx + 3000),
                _synth_ratio_df(item["s4h"], "longShortRatio", seed + idx + 4000),
                _synth_ratio_df(item["s4h"], "buySellRatio", seed + idx + 5000),
                price,
                funding_rate=funding_rate,
            )
            liq_source = "SYNTHETIC_OHLCV_PROXY"

        fwd_start_ms = (t_ms // 60_000) * 60_000
        fwd_i0 = bisect_right(ts_1m, fwd_start_ms - 1)
        fwd_i1 = min(len(candles_1m), fwd_i0 + (config.MAX_HOLD_HOURS + 2) * 60)
        fwd_1m = candles_1m[fwd_i0:fwd_i1]
        fwd_end_ms = fwd_1m[-1][0] + 60_000 if fwd_1m else t_ms + 60_000
        fwd_ticks = {int(b[0]): ticks_by_minute[int(b[0])] for b in fwd_1m if int(b[0]) in ticks_by_minute}
        fwd_funding = funding_all[bisect_right(funding_ts, t_ms) : bisect_right(funding_ts, fwd_end_ms)]

        panel.append({
            "scenario_id": f"SYN-{idx + 1:03d}",
            "t_ms": t_ms,
            "timestamp_utc": datetime.fromtimestamp(t_ms / 1000, timezone.utc).isoformat().replace("+00:00", "Z"),
            "regime": item["regime"],
            "price": price,
            # Same as the live cycle (strategy 0.4): 4h price-dependent fields use the price at the state time.
            "data_4h": with_live_price(item["d4h"], price),
            "data_15m": item["d15m"],
            "liq_15m": liq_15m,
            "liq_4h": liq_4h,
            "liquidation_source": liq_source,
            "fwd_1m": fwd_1m,
            "fwd_ticks": fwd_ticks,
            "fwd_funding": fwd_funding,
            "fwd_end_ms": fwd_end_ms,
        })
    return panel


def _simulate_subagent_replies(
    snap: dict[str, Any],
    seed: int,
    *,
    liquidation_enabled: bool = True,
) -> tuple[dict[str, str], dict[str, str], dict[str, str] | None]:
    """Dry-run simulator matching TechnicalSchema, VolumeSchema, and optional LiquidationSchema."""
    d4, d15 = snap["data_4h"], snap["data_15m"]
    price = snap["price"]

    macro_bull = d4["ema_34"] > d4["ema_89"]
    micro_bull = d15["ema_34"] > d15["ema_89"]
    if macro_bull and micro_bull:
        t_bias = "STRONGLY_BULLISH" if d15["rsi_13"] > d15["rsi_47"] else "BULLISH"
    elif (not macro_bull) and (not micro_bull):
        t_bias = "STRONGLY_BEARISH" if d15["rsi_13"] < d15["rsi_47"] else "BEARISH"
    else:
        t_bias = "NEUTRAL"

    tech_raw = json.dumps({
        "general_analysis": f"4H EMA stack is {'BULLISH' if macro_bull else 'BEARISH'} and 15m EMA stack is {'BULLISH' if micro_bull else 'BEARISH'} in {snap['regime']} regime.",
        "trend_state": f"MACRO: {'BULLISH' if macro_bull else 'BEARISH'} | MICRO: {'BULLISH' if micro_bull else 'BEARISH'} | STATUS: {'ALIGNMENT' if macro_bull == micro_bull else 'CONFLICT'}",
        "momentum_divergence": f"RSI_FAST: {d15['rsi_13']:.1f} | RSI_SLOW: {d15['rsi_47']:.1f} | DELTA: {d15['rsi_delta']:+.1f} | STATE: {'EXPANSION' if abs(d15['rsi_delta']) > 3 else 'NEUTRAL'}",
        "key_level_interaction": f"SUPPORT: ${d15['calculated_support']:,.2f} | RESISTANCE: ${d15['calculated_resistance']:,.2f}",
        "bias": t_bias,
    })
    tech = agents.parse_reply(tech_raw, agents.TechnicalSchema, "subagent_technical")

    vol_ratio = d15["volume"] / max(d15["vma_20"], 1e-9)
    cands = trade_operator.candidate_targets(
        d4,
        d15,
        price,
        snap["liq_15m"] if liquidation_enabled else None,
        snap["liq_4h"] if liquidation_enabled else None,
    )
    want_long = "BULLISH" in t_bias or (t_bias == "NEUTRAL" and snap["regime"] == "uptrend")
    cand_list = cands["long"] if want_long else cands["short"]
    valid_cands = [c for c in cand_list if c.get("within_reach") and c.get("clears_min_rr")]
    reachable_cands = [c for c in cand_list if c.get("within_reach")]
    if valid_cands:
        target_px = float(valid_cands[0]["price"])
    elif reachable_cands:
        target_px = float(reachable_cands[-1]["price"])
    else:
        target_px = price + 2.0 * d4["atr_14"] if want_long else max(0.01, price - 2.0 * d4["atr_14"])
    dist_pct = abs(target_px - price) / price * 100.0
    v_bias = "BULLISH" if (want_long and vol_ratio >= 0.9) else "BEARISH" if ((not want_long) and vol_ratio >= 0.9) else "NEUTRAL"

    vol_raw = json.dumps({
        "general_analysis": f"Volume ratio {vol_ratio:.2f}x VMA_20 with price {d15['va_status']}. Nearest structural magnet sits {dist_pct:.2f}% away.",
        "liquidity_state": f"STATUS: {d15['va_status']} | POC: ${d15['poc_price']:,.2f}",
        "volume_momentum": f"VOL_VS_VMA: {vol_ratio:.2f} | STATE: {'EXPANSION' if vol_ratio > 1.05 else 'CONTRACTION'}",
        "magnet_target": f"TARGET: {target_px:.2f} | DISTANCE: {dist_pct:.2f}%",
        "bias": v_bias,
    })
    vol = agents.parse_reply(vol_raw, agents.VolumeSchema, "subagent_volume")

    liq: dict[str, str] | None = None
    if liquidation_enabled:
        asym = snap["liq_15m"].get("asymmetry_ratio") or 1.0
        l_bias = "BULLISH" if asym > 1.15 else "BEARISH" if asym < 0.85 else "NEUTRAL"
        liq_raw = json.dumps({
            "general_analysis": f"15m liquidation asymmetry ratio {asym:.2f}; top L/S {snap['liq_15m']['long_short_ratio']:.2f}.",
            "nearest_15m_nodes": f"ASYMMETRY: {asym:.2f} | OI_DELTA: {snap['liq_15m']['open_interest_delta_pct']:+.2f}%",
            "nearest_4h_nodes": f"4H_ASYMMETRY: {snap['liq_4h'].get('asymmetry_ratio') or 1.0:.2f}",
            "crowding_and_squeeze": f"LS_RATIO: {snap['liq_15m']['long_short_ratio']:.2f} | FUNDING: {snap['liq_15m']['funding_rate']*100:+.4f}%",
            "bias": l_bias,
        })
        liq = agents.parse_reply(liq_raw, agents.LiquidationSchema, "subagent_liquidation")
    return tech, vol, liq


def _simulate_orchestrator_reply(
    strategy: str,
    model: str,
    snap: dict[str, Any],
    tech: dict[str, str],
    vol: dict[str, str],
    liq: dict[str, str] | None,
    rng: random.Random,
) -> tuple[dict[str, str], int]:
    """Dry-run Orchestrator simulation reflecting Defensive vs Greedy & tier behavior."""
    biases = [tech["bias"], vol["bias"]] + ([liq["bias"]] if liq is not None else [])
    bull_score = sum(1 for b in biases if "BULLISH" in b)
    bear_score = sum(1 for b in biases if "BEARISH" in b)
    liq_15m = snap["liq_15m"] if liq is not None else None
    liq_4h = snap["liq_4h"] if liq is not None else None

    if strategy == "defensive":
        if bull_score >= 2 and "BEARISH" not in tech["bias"] and snap["regime"] != "chop_range":
            verdict = "GO LONG"
        elif bear_score >= 2 and "BULLISH" not in tech["bias"] and snap["regime"] != "chop_range":
            verdict = "GO SHORT"
        else:
            verdict = "SIT ON HANDS"
        if verdict != "SIT ON HANDS" and trade_operator.best_valid_target(snap["data_4h"], snap["data_15m"], snap["price"], verdict, liq_15m, liq_4h) is None:
            verdict = "SIT ON HANDS"
    else:
        if bull_score >= 2 or (bull_score == 1 and bear_score == 0 and snap["regime"] != "downtrend"):
            verdict = "GO LONG"
        elif bear_score >= 2 or (bear_score == 1 and bull_score == 0 and snap["regime"] != "uptrend"):
            verdict = "GO SHORT"
        else:
            verdict = "SIT ON HANDS"

    # Subtle tier divergence on borderline setups (higher tiers marginally more selective)
    noise = rng.random()
    if model == TIER3_PRIMARY and verdict == "SIT ON HANDS" and noise < 0.14 and (bull_score == 1 or bear_score == 1):
        verdict = "GO LONG" if bull_score >= bear_score else "GO SHORT"
    elif model in ("gemini-3.6-flash", "gemini-3.8-flash") and verdict != "SIT ON HANDS" and bull_score == bear_score + 1 and noise < 0.08:
        verdict = "SIT ON HANDS"

    liq_lbl = liq["bias"] if liq is not None else "DISABLED"
    raw = json.dumps({
        "executive_summary": f"[{model}] {strategy.capitalize()} synthesis in {snap['regime']}: bull={bull_score}, bear={bear_score} -> {verdict}.",
        "confluence_matrix": f"TECH: {tech['bias']} | VOL: {vol['bias']} | LIQ: {liq_lbl}",
        "risk_vector": f"REGIME: {snap['regime']} | STRATEGY: {strategy.upper()}",
        "final_verdict": verdict,
    })
    parsed = agents.parse_reply(raw, agents.OrchestratorSchema, f"orchestrator_{strategy}")
    latency_ms = {"gemini-4-hydrogen": 1450, "gemini-3.8-flash": 820, "gemini-3.6-flash": 640, TIER3_PRIMARY: 410}.get(model, 550)
    return parsed, latency_ms


def _is_daily_quota_error(err: errors.APIError) -> bool:
    for v in agents.quota_violations(getattr(err, "details", None)):
        if "perday" in str(v.get("quotaId", "")).lower():
            return True
    hay = f"{err} {getattr(err, 'details', '')}".lower()
    return any(kw in hay for kw in ("perday", "per_day", "requestsperday"))


def _is_not_found_error(err: errors.APIError) -> bool:
    if getattr(err, "code", None) == 404:
        return True
    hay = f"{err} {getattr(err, 'status', '')}".lower()
    return "not_found" in hay or "not found" in hay


def _call_with_retry(
    client: Any,
    model: str,
    prompt: str,
    schema: type,
    *,
    max_attempts: int = 3,
) -> tuple[str, int]:
    """Call Gemini with retry on short 429s/5xx; raise ModelQuotaError on daily quota / >65s / 404."""
    config_dict = {"response_mime_type": "application/json", "response_schema": schema}
    for attempt in range(1, max_attempts + 1):
        t0 = time.perf_counter()
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=config_dict,
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            agents.record_token_usage(resp, model, "research")
            return resp.text, latency_ms
        except errors.APIError as err:
            print(f"[live] {model} attempt {attempt}/{max_attempts} failed after {time.perf_counter() - t0:.1f}s: HTTP {getattr(err, 'code', None)}", file=sys.stderr, flush=True)
            code = getattr(err, "code", None)
            if _is_not_found_error(err):
                raise ModelQuotaError(f"{model} unavailable (404): {err}") from err
            if code == 429:
                if _is_daily_quota_error(err):
                    raise ModelQuotaError(f"{model} daily quota exhausted (429): {err}") from err
                delay = agents._retry_delay(err)
                if delay is not None and delay > 65.0:
                    raise ModelQuotaError(f"{model} retryDelay {delay:.1f}s > 65s: {err}") from err
                wait = float(delay) if delay is not None else min(60.0, float(2 ** attempt))
                if attempt == max_attempts:
                    raise ModelQuotaError(f"{model} 429 persisted after {max_attempts} attempts: {err}") from err
                time.sleep(wait)
                continue
            if code is not None and code >= 500:
                if attempt == max_attempts:
                    raise
                time.sleep(float(2 ** attempt))
                continue
            raise
        except Exception as err:
            if "httpx" in type(err).__module__ or isinstance(err, TimeoutError):
                if attempt == max_attempts:
                    raise
                time.sleep(float(2 ** attempt))
                continue
            raise
    raise AssertionError("unreachable")


def _cache_key(scenario_id: str, role: str, model: str, prompt: str) -> tuple[str, str]:
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    key = hashlib.sha256(f"{scenario_id}|{role}|{model}|{prompt_hash}".encode("utf-8")).hexdigest()[:24]
    return key, prompt_hash


def _cache_read_or_call(
    cache_dir: Path,
    scenario_id: str,
    role: str,
    model: str,
    prompt: str,
    *,
    client: Any,
    schema: type,
    budget: dict[str, int],
    exhausted_models: set[str] | None = None,
) -> tuple[str, int, bool]:
    key, prompt_hash = _cache_key(scenario_id, role, model, prompt)
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        budget["cache_hits"] = budget.get("cache_hits", 0) + 1
        return cached["text"], int(cached.get("latency_ms", 0)), True

    if exhausted_models is not None and model in exhausted_models:
        raise ModelQuotaError(f"{model} already marked quota-exhausted in this run.")

    if budget["used"] >= budget["max_calls"]:
        raise RuntimeError(f"Reached --max-calls ceiling ({budget['max_calls']}); cached {budget['used']} calls cleanly.")

    try:
        attempts = 3 if model in (TIER3_PRIMARY, TIER3_FALLBACK) else 1
        text, latency_ms = _call_with_retry(client, model, prompt, schema, max_attempts=attempts)
        _FAIL_STREAK[model] = 0
    except ModelQuotaError as qerr:
        # Per-minute 429s on tier_3 are transient: only a real daily quota marks tier_3 exhausted.
        if exhausted_models is not None and (model not in (TIER3_PRIMARY, TIER3_FALLBACK) or "daily quota" in str(qerr)):
            exhausted_models.add(model)
        raise
    except (errors.ServerError, TimeoutError):
        _FAIL_STREAK[model] = _FAIL_STREAK.get(model, 0) + 1
        if exhausted_models is not None and _FAIL_STREAK[model] >= 2 and model not in (TIER3_PRIMARY, TIER3_FALLBACK):
            exhausted_models.add(model)
            print(f"[live] {model} marked unavailable for this run after repeated 5xx/timeouts", file=sys.stderr, flush=True)
        raise

    budget["used"] += 1
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "scenario_id": scenario_id, "role": role, "model": model,
        "prompt_hash": prompt_hash, "latency_ms": latency_ms, "text": text,
    }, indent=2), encoding="utf-8")
    os.replace(tmp, cache_path)
    time.sleep(LIVE_CALL_PACE_SECONDS)
    return text, latency_ms, False


def _call_tier3_with_cascade(
    cache_dir: Path,
    scenario_id: str,
    role: str,
    prompt: str,
    *,
    client: Any,
    schema: type,
    budget: dict[str, int],
    exhausted_models: set[str],
) -> tuple[str, int, bool, str]:
    """Use tier_3_wide primary (`gemini-3.5-flash-lite`), cascading to `gemini-3.1-flash-lite` on quota."""
    for cached_model in (TIER3_PRIMARY, TIER3_FALLBACK):
        key, _ = _cache_key(scenario_id, role, cached_model, prompt)
        if (cache_dir / f"{key}.json").exists():
            txt, lat, hit = _cache_read_or_call(
                cache_dir, scenario_id, role, cached_model, prompt,
                client=client, schema=schema, budget=budget, exhausted_models=exhausted_models,
            )
            return txt, lat, hit, cached_model

    last_err: Exception | None = None
    for round_idx in range(4):
        if round_idx:
            print(f"[live] tier_3 busy; cooling down 30s (round {round_idx + 1}/4)", file=sys.stderr, flush=True)
            time.sleep(30)
        for model in (TIER3_PRIMARY, TIER3_FALLBACK):
            if model in exhausted_models:
                continue
            try:
                txt, lat, hit = _cache_read_or_call(
                    cache_dir, scenario_id, role, model, prompt,
                    client=client, schema=schema, budget=budget, exhausted_models=exhausted_models,
                )
                return txt, lat, hit, model
            except (ModelQuotaError, errors.ServerError, TimeoutError) as err:
                last_err = err
    raise ModelQuotaError(f"tier_3_wide unavailable after cooldown rounds: {last_err}")


def _evaluate_operator_and_resolve(
    snap: dict[str, Any], verdict: str, vol_report: dict[str, str], targets: dict[str, list[dict]]
) -> dict[str, Any]:
    if verdict == "SIT ON HANDS":
        return {"action": "SIT_ON_HANDS", "rejection_reason": None, "result": None, "pnl_net": 0.0, "r_multiple": 0.0}

    price = snap["price"]
    d15, d4 = snap["data_15m"], snap["data_4h"]
    threat = d15["calculated_support"] if verdict == "GO LONG" else d15["calculated_resistance"]
    # Strategy 0.4, as in the live pipeline: target = closest Python-checked candidate on the chosen side.
    magnet_parsed = trade_operator.parse_magnet_target(vol_report.get("magnet_target", "")) is not None
    chosen = trade_operator.select_target(targets, verdict)
    if chosen is None:
        return {
            "action": "REJECTED",
            "magnet_parsed": magnet_parsed,
            "rejection_reason": "NO_VALID_TARGET_FOR_SIDE",
            "result": None,
            "pnl_net": 0.0,
            "r_multiple": 0.0,
        }
    magnet = float(chosen["price"])

    order = trade_operator.compute_order(verdict, price, d15["atr_14"], threat, magnet, atr_4h=d4["atr_14"])
    if order is None or not order.valid:
        return {
            "action": "REJECTED",
            "magnet_parsed": magnet_parsed,
            "rejection_reason": order.rejection_reason if order else "UNKNOWN_VERDICT",
            "result": None,
            "pnl_net": 0.0,
            "r_multiple": 0.0,
        }

    trade = {
        "symbol": "BTC/USDT:USDT",
        "status": "OPEN",
        "entry_timestamp": snap["t_ms"] / 1000.0,
        "verdict": verdict,
        "entry_price": price,
        "stop_loss": order.stop_loss,
        "take_profit": order.take_profit,
        "position_size_usd": order.position_size_usd,
        "risk_usd": order.risk_usd,
    }
    res = ledger.resolve_trade(
        trade,
        snap["fwd_1m"],
        ticks_by_minute=snap["fwd_ticks"],
        funding_rates=snap["fwd_funding"],
        now_ms=snap["fwd_end_ms"],
    )
    if res is None:
        return {
            "action": "OPENED_UNRESOLVED_HORIZON",
            "magnet_parsed": magnet_parsed,
            "rejection_reason": None,
            "stop_loss": round(order.stop_loss, 2),
            "take_profit": round(order.take_profit, 2),
            "net_rr": round(order.risk_reward_ratio or 0.0, 2),
            "result": None,
            "pnl_net": 0.0,
            "r_multiple": 0.0,
        }

    return {
        "action": "OPENED",
        "magnet_parsed": magnet_parsed,
        "rejection_reason": None,
        "stop_loss": round(order.stop_loss, 2),
        "take_profit": round(order.take_profit, 2),
        "net_rr": round(order.risk_reward_ratio or 0.0, 2),
        "leverage": round(order.leverage_used or 0.0, 2),
        "result": res.result,
        "resolution_method": res.resolution_method,
        "pnl_net": res.pnl_net,
        "r_multiple": res.r_multiple,
        "mae_pct": res.mae_pct,
        "mfe_pct": res.mfe_pct,
    }


def _schema_error_subagent(role: str, reason: str) -> dict[str, str]:
    if role == "subagent_technical":
        return {
            "general_analysis": f"SCHEMA_ERROR: {reason}",
            "trend_state": "SCHEMA_ERROR",
            "momentum_divergence": "SCHEMA_ERROR",
            "key_level_interaction": "SCHEMA_ERROR",
            "bias": "NEUTRAL",
        }
    if role == "subagent_volume":
        return {
            "general_analysis": f"SCHEMA_ERROR: {reason}",
            "liquidity_state": "SCHEMA_ERROR",
            "volume_momentum": "SCHEMA_ERROR",
            "magnet_target": "TARGET: 0 | DISTANCE: 0%",
            "bias": "NEUTRAL",
        }
    return {
        "general_analysis": f"SCHEMA_ERROR: {reason}",
        "nearest_15m_nodes": "SCHEMA_ERROR",
        "nearest_4h_nodes": "SCHEMA_ERROR",
        "crowding_and_squeeze": "SCHEMA_ERROR",
        "bias": "NEUTRAL",
    }


def _aggregate_liquidation_source(sources: set[str]) -> str:
    if not sources:
        return "SYNTHETIC_OHLCV_PROXY"
    if len(sources) == 1:
        return next(iter(sources))
    return "MIXED"


def run_evaluation(
    dataset: dict[str, Any],
    *,
    mode: str = "dry-run",
    count: int = 40,
    golden: int = 12,
    cadence_minutes: int = 120,
    seed: int = 42,
    max_calls: int = 60,
    cache_dir: Path = CACHE_DIR,
    liquidation_enabled: bool = True,
    only_last_days: int | None = None,
    split_recent_days: int | None = None,
    exact_timestamps: list[int] | None = None,
) -> dict[str, Any]:
    """Run Layer 2 (tier_3_wide panel) and Layer 3 (Golden tier bake-off) evaluation."""
    panel = build_stratified_panel(
        dataset,
        count=count,
        cadence_minutes=cadence_minutes,
        seed=seed,
        only_last_days=only_last_days,
        split_recent_days=split_recent_days,
        exact_timestamps=exact_timestamps,
    )
    golden_count = min(golden, len(panel))
    rng = random.Random(seed + 77)

    client = None
    budget = {"used": 0, "max_calls": max_calls, "cache_hits": 0}
    exhausted_models: set[str] = set()
    pending_quota_calls = 0
    tier3_outage_streak = 0

    if mode == "live":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when running --mode live.")
        client = agents.make_client(api_key)

    schema_checks = {"total": 0, "valid": 0}
    records: list[dict[str, Any]] = []
    tier_results: dict[str, dict[str, Any]] = {
        m: {"verdicts": {}, "latencies": [], "schema_valid": 0, "schema_total": 0, "quota_exhausted": 0}
        for _, m in BAKEOFF_TIERS
    }
    liq_sources: set[str] = set()

    for idx, snap in enumerate(panel):
        sid = snap["scenario_id"]
        liq_sources.add(snap["liquidation_source"])
        targets = trade_operator.candidate_targets(
            snap["data_4h"],
            snap["data_15m"],
            snap["price"],
            snap["liq_15m"] if liquidation_enabled else None,
            snap["liq_4h"] if liquidation_enabled else None,
        )
        is_golden = idx < golden_count

        subagent_quota_failed = False
        subagent_schema_failed = False
        tech: dict[str, str] | None = None
        vol: dict[str, str] | None = None
        liq: dict[str, str] | None = None

        if mode == "dry-run":
            tech, vol, liq = _simulate_subagent_replies(snap, seed + idx, liquidation_enabled=liquidation_enabled)
            n_sub = 3 if liquidation_enabled else 2
            schema_checks["total"] += n_sub
            schema_checks["valid"] += n_sub
        else:
            tp = agents.build_skill_technical_prompt(agents.build_tech_payload(snap["data_4h"], snap["data_15m"]))
            vp = agents.build_skill_volume_prompt(agents.build_vol_payload(snap["data_4h"], snap["data_15m"], candidate_targets=targets))
            sub_specs: list[tuple[str, str, type]] = [
                ("subagent_technical", tp, agents.TechnicalSchema),
                ("subagent_volume", vp, agents.VolumeSchema),
            ]
            if liquidation_enabled:
                lp = agents.build_skill_liquidation_prompt(agents.build_liquidation_payload(snap["liq_15m"], snap["liq_4h"]))
                sub_specs.append(("subagent_liquidation", lp, agents.LiquidationSchema))

            parsed_subs: dict[str, dict[str, str]] = {}
            for role, prompt, schema in sub_specs:
                try:
                    raw_txt, _, hit, _ = _call_tier3_with_cascade(
                        cache_dir, sid, role, prompt,
                        client=client, schema=schema, budget=budget, exhausted_models=exhausted_models,
                    )
                    if not hit:
                        tier3_outage_streak = 0
                    schema_checks["total"] += 1
                    try:
                        parsed_subs[role] = agents.parse_reply(raw_txt, schema, role)
                        schema_checks["valid"] += 1
                    except agents.InvalidReplyError as err:
                        parsed_subs[role] = _schema_error_subagent(role, err.reason)
                        subagent_schema_failed = True
                except ModelQuotaError:
                    tier3_outage_streak += 1
                    if tier3_outage_streak >= MAX_CONSECUTIVE_TIER3_OUTAGES:
                        raise RuntimeError(
                            f"Stopping early: tier_3_wide unavailable for {tier3_outage_streak} consecutive calls "
                            f"(cached {budget['used']} new calls cleanly; resume later)."
                        )
                    subagent_quota_failed = True
                    pending_quota_calls += 1
                    parsed_subs[role] = _schema_error_subagent(role, "QUOTA_EXHAUSTED")

            tech = parsed_subs["subagent_technical"]
            vol = parsed_subs["subagent_volume"]
            liq = parsed_subs.get("subagent_liquidation") if liquidation_enabled else None

        strat_out: dict[str, dict[str, Any]] = {}
        for strat in ("defensive", "greedy"):
            models_to_run = [m for _, m in BAKEOFF_TIERS] if is_golden else [TIER3_PRIMARY]
            per_model_orch: dict[str, dict[str, Any]] = {}

            for m in models_to_run:
                if subagent_quota_failed:
                    pending_quota_calls += 1
                    per_model_orch[m] = {"status": "QUOTA_EXHAUSTED", "report": None, "latency_ms": None, "outcome": None}
                    if is_golden:
                        tier_results[m]["quota_exhausted"] += 1
                    continue
                if subagent_schema_failed:
                    err_report = {
                        "executive_summary": "SCHEMA_ERROR in upstream subagent output.",
                        "confluence_matrix": "SCHEMA_ERROR",
                        "risk_vector": "SCHEMA_ERROR",
                        "final_verdict": "SCHEMA_ERROR",
                    }
                    err_outcome = {"action": "SCHEMA_ERROR", "rejection_reason": "SUBAGENT_SCHEMA_ERROR", "result": None, "pnl_net": 0.0, "r_multiple": 0.0}
                    per_model_orch[m] = {"status": "SCHEMA_ERROR", "report": err_report, "latency_ms": 0, "outcome": err_outcome}
                    if is_golden:
                        tier_results[m]["verdicts"][f"{sid}:{strat}"] = "SCHEMA_ERROR"
                        tier_results[m]["schema_total"] += 1
                    continue

                if mode == "dry-run":
                    assert tech is not None and vol is not None
                    orch, lat = _simulate_orchestrator_reply(strat, m, snap, tech, vol, liq, rng)
                    schema_checks["total"] += 1
                    schema_checks["valid"] += 1
                    outcome = _evaluate_operator_and_resolve(snap, orch["final_verdict"], vol, targets)
                    per_model_orch[m] = {"status": "OK", "report": orch, "latency_ms": lat, "outcome": outcome}
                    if is_golden:
                        tier_results[m]["verdicts"][f"{sid}:{strat}"] = orch["final_verdict"]
                        tier_results[m]["latencies"].append(lat)
                        tier_results[m]["schema_valid"] += 1
                        tier_results[m]["schema_total"] += 1
                else:
                    assert tech is not None and vol is not None
                    op = agents.build_skill_orchestrator_prompt(
                        strat, tech, vol, liq if liquidation_enabled else None, snap["price"], candidate_targets=targets,
                    )
                    try:
                        if m == TIER3_PRIMARY:
                            o_txt, lat, hit, used_m = _call_tier3_with_cascade(
                                cache_dir, sid, f"orchestrator_{strat}", op,
                                client=client, schema=agents.OrchestratorSchema, budget=budget, exhausted_models=exhausted_models,
                            )
                            if not hit:
                                tier3_outage_streak = 0
                        else:
                            o_txt, lat, _ = _cache_read_or_call(
                                cache_dir, sid, f"orchestrator_{strat}", m, op,
                                client=client, schema=agents.OrchestratorSchema, budget=budget, exhausted_models=exhausted_models,
                            )
                            used_m = m
                    except (ModelQuotaError, errors.ServerError, TimeoutError):
                        if m == TIER3_PRIMARY:
                            tier3_outage_streak += 1
                            if tier3_outage_streak >= MAX_CONSECUTIVE_TIER3_OUTAGES:
                                raise RuntimeError(
                                    f"Stopping early: tier_3_wide unavailable for {tier3_outage_streak} consecutive calls "
                                    f"(cached {budget['used']} new calls cleanly; resume later)."
                                )
                        pending_quota_calls += 1
                        per_model_orch[m] = {"status": "QUOTA_EXHAUSTED", "report": None, "latency_ms": None, "outcome": None}
                        if is_golden:
                            tier_results[m]["quota_exhausted"] += 1
                        continue

                    schema_checks["total"] += 1
                    try:
                        orch = agents.parse_reply(o_txt, agents.OrchestratorSchema, f"orchestrator_{strat}")
                        schema_checks["valid"] += 1
                        outcome = _evaluate_operator_and_resolve(snap, orch["final_verdict"], vol, targets)
                        per_model_orch[m] = {"status": "OK", "actual_model": used_m, "report": orch, "latency_ms": lat, "outcome": outcome}
                        if is_golden:
                            tier_results[m]["verdicts"][f"{sid}:{strat}"] = orch["final_verdict"]
                            tier_results[m]["latencies"].append(lat)
                            tier_results[m]["schema_valid"] += 1
                            tier_results[m]["schema_total"] += 1
                    except agents.InvalidReplyError as err:
                        err_report = {
                            "executive_summary": f"SCHEMA_ERROR: {err.reason}",
                            "confluence_matrix": "SCHEMA_ERROR",
                            "risk_vector": "SCHEMA_ERROR",
                            "final_verdict": "SCHEMA_ERROR",
                        }
                        err_outcome = {"action": "SCHEMA_ERROR", "rejection_reason": err.reason[:120], "result": None, "pnl_net": 0.0, "r_multiple": 0.0}
                        per_model_orch[m] = {"status": "SCHEMA_ERROR", "actual_model": used_m, "report": err_report, "latency_ms": lat, "outcome": err_outcome}
                        if is_golden:
                            tier_results[m]["verdicts"][f"{sid}:{strat}"] = "SCHEMA_ERROR"
                            tier_results[m]["latencies"].append(lat)
                            tier_results[m]["schema_total"] += 1

            base_entry = per_model_orch[TIER3_PRIMARY]
            strat_out[strat] = {
                "status": base_entry.get("status", "OK"),
                "orchestrator": base_entry["report"],
                "outcome": base_entry["outcome"] or {
                    "action": "QUOTA_EXHAUSTED",
                    "rejection_reason": "QUOTA_EXHAUSTED",
                    "result": None,
                    "pnl_net": 0.0,
                    "r_multiple": 0.0,
                },
                "tier_bakeoff": per_model_orch if is_golden else {},
            }

        records.append({
            "scenario_id": sid,
            "t_ms": snap["t_ms"],
            "timestamp_utc": snap["timestamp_utc"],
            "regime": snap["regime"],
            "price": round(snap["price"], 2),
            "atr_15m_pct": round(snap["data_15m"]["atr_14"] / snap["price"] * 100.0, 3),
            "atr_4h_pct": round(snap["data_4h"]["atr_14"] / snap["price"] * 100.0, 3),
            "liquidation_source": snap["liquidation_source"],
            "subagents": {"technical": tech, "volume_liquidity": vol, "liquidation_heatmap": liq},
            "strategies": strat_out,
        })

    # Aggregate Layer 2 summary per strategy (using baseline tier_3_wide over panel)
    layer2: dict[str, Any] = {}
    for strat in ("defensive", "greedy"):
        verdicts = Counter()
        rejections = Counter()
        outcomes = Counter()
        regime_verdicts: dict[str, dict[str, int]] = {}
        r_vals: list[float] = []
        opened = 0
        parsed_ok = 0
        parse_attempts = 0
        evaluated_snaps = 0

        for rec in records:
            s_entry = rec["strategies"][strat]
            if s_entry.get("orchestrator") is None:
                continue
            evaluated_snaps += 1
            v = s_entry["orchestrator"]["final_verdict"]
            out = s_entry["outcome"]
            verdicts[v] += 1
            rv = regime_verdicts.setdefault(rec["regime"], {"GO LONG": 0, "GO SHORT": 0, "SIT ON HANDS": 0})
            rv[v] = rv.get(v, 0) + 1
            if out["action"] == "REJECTED" and out.get("rejection_reason"):
                rejections[out["rejection_reason"]] += 1
            if "magnet_parsed" in out:
                parse_attempts += 1
                if out["magnet_parsed"]:
                    parsed_ok += 1
            if out["action"] == "OPENED" and out.get("result"):
                opened += 1
                outcomes[out["result"]] += 1
                r_vals.append(float(out["r_multiple"]))

        decided = outcomes["WIN"] + outcomes["LOSS"]
        layer2[strat] = {
            "snapshots": evaluated_snaps,
            "verdicts": dict(verdicts),
            "sit_rate_pct": round(verdicts["SIT ON HANDS"] / evaluated_snaps * 100.0, 1) if evaluated_snaps else 0.0,
            "opened_trades": opened,
            "outcomes": dict(outcomes),
            "win_rate_pct": round(outcomes["WIN"] / decided * 100.0, 1) if decided else 0.0,
            "avg_r": round(sum(r_vals) / len(r_vals), 3) if r_vals else 0.0,
            "total_r": round(sum(r_vals), 3),
            "rejections": dict(rejections),
            "magnet_parse_rate_pct": round(parsed_ok / parse_attempts * 100.0, 1) if parse_attempts else 100.0,
            "regime_verdicts": regime_verdicts,
        }

    # Aggregate Layer 3 Tier Bake-Off (Golden subset)
    tier_names = [m for _, m in BAKEOFF_TIERS]
    agreement_matrix: dict[str, dict[str, float]] = {}
    for m1 in tier_names:
        agreement_matrix[m1] = {}
        v1 = tier_results[m1]["verdicts"]
        for m2 in tier_names:
            v2 = tier_results[m2]["verdicts"]
            shared_keys = [k for k in v1.keys() if k in v2]
            if shared_keys:
                matches = sum(1 for k in shared_keys if v1[k] == v2[k])
                agreement_matrix[m1][m2] = round(matches / len(shared_keys) * 100.0, 1)
            else:
                agreement_matrix[m1][m2] = 100.0 if m1 == m2 else 0.0

    verdict_flips: list[dict[str, Any]] = []
    for rec in records[:golden_count]:
        for strat in ("defensive", "greedy"):
            bake = rec["strategies"][strat]["tier_bakeoff"]
            t0_rep = (bake.get("gemini-4-hydrogen") or {}).get("report")
            t3_rep = (bake.get(TIER3_PRIMARY) or {}).get("report")
            if t0_rep is not None and t3_rep is not None:
                t0_v = t0_rep["final_verdict"]
                t3_v = t3_rep["final_verdict"]
                if t0_v != t3_v:
                    verdict_flips.append({
                        "scenario_id": rec["scenario_id"],
                        "regime": rec["regime"],
                        "strategy": strat,
                        "tier_0_verdict": t0_v,
                        "tier_3_verdict": t3_v,
                        "tier_0_summary": t0_rep["executive_summary"],
                        "tier_3_summary": t3_rep["executive_summary"],
                    })

    per_tier_summary = {}
    for tier_label, m in BAKEOFF_TIERS:
        vmap = tier_results[m]["verdicts"]
        lats = tier_results[m]["latencies"]
        trade_cnt = sum(1 for v in vmap.values() if v in ("GO LONG", "GO SHORT"))
        s_total = tier_results[m]["schema_total"]
        s_valid = tier_results[m]["schema_valid"]
        per_tier_summary[m] = {
            "tier": tier_label,
            "decisions": len(vmap),
            "quota_exhausted": tier_results[m]["quota_exhausted"],
            "trade_rate_pct": round(trade_cnt / len(vmap) * 100.0, 1) if vmap else 0.0,
            "avg_latency_ms": round(sum(lats) / len(lats)) if lats else 0,
            "schema_valid_pct": round(s_valid / s_total * 100.0, 1) if s_total else 100.0,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "mode": mode,
        "liquidation_enabled": liquidation_enabled,
        "liquidation_source": _aggregate_liquidation_source(liq_sources),
        "live_calls_made": budget["used"],
        "cache_hits": budget["cache_hits"],
        "pending_quota_calls": pending_quota_calls,
        "dataset_meta": dataset.get("meta", {}),
        "schema_compliance_pct": round(schema_checks["valid"] / schema_checks["total"] * 100.0, 2) if schema_checks["total"] else 100.0,
        "layer2_summary": layer2,
        "layer3_bakeoff": {
            "golden_snapshots": golden_count,
            "tier_names": tier_names,
            "agreement_matrix": agreement_matrix,
            "per_tier": per_tier_summary,
            "verdict_flips": verdict_flips,
            "tier0_vs_tier3_agreement_pct": agreement_matrix["gemini-4-hydrogen"][TIER3_PRIMARY],
        },
        "scenarios": records,
    }


def _summarize_ab_arm(pairs: list[tuple[dict[str, Any], str, dict[str, Any]]]) -> dict[str, Any]:
    """Aggregate strategy performance over matched snapshots."""
    verdicts = Counter()
    rejections = Counter()
    outcomes = Counter()
    r_vals: list[float] = []
    opened = 0
    evaluated = 0
    for _, _, s_entry in pairs:
        orch = s_entry.get("orchestrator")
        if orch is None:
            continue
        evaluated += 1
        verdicts[orch["final_verdict"]] += 1
        out = s_entry.get("outcome") or {}
        if out.get("action") == "REJECTED" and out.get("rejection_reason"):
            rejections[out["rejection_reason"]] += 1
        if out.get("action") == "OPENED" and out.get("result"):
            opened += 1
            outcomes[out["result"]] += 1
            r_vals.append(float(out.get("r_multiple") or 0.0))

    decided = outcomes["WIN"] + outcomes["LOSS"]
    return {
        "snapshots": evaluated,
        "verdicts": dict(verdicts),
        "sit_rate_pct": round(verdicts["SIT ON HANDS"] / evaluated * 100.0, 1) if evaluated else 0.0,
        "opened_trades": opened,
        "outcomes": dict(outcomes),
        "win_rate_pct": round(outcomes["WIN"] / decided * 100.0, 1) if decided else 0.0,
        "avg_r": round(sum(r_vals) / len(r_vals), 3) if r_vals else 0.0,
        "total_r": round(sum(r_vals), 3),
        "rejections": dict(rejections),
    }


def _outcome_r(s_entry: dict[str, Any]) -> float:
    out = s_entry.get("outcome") or {}
    if out.get("action") == "OPENED" and out.get("result"):
        return float(out.get("r_multiple") or 0.0)
    return 0.0


def _outcome_result_label(s_entry: dict[str, Any]) -> str:
    out = s_entry.get("outcome") or {}
    return str(out.get("result") or out.get("rejection_reason") or out.get("action") or "UNKNOWN")


def _format_liq_summary(liq_rep: dict[str, Any] | None) -> str:
    if not isinstance(liq_rep, dict):
        return "Disabled"
    bias = liq_rep.get("bias", "N/A")
    gen = liq_rep.get("general_analysis", "")
    nodes_15 = liq_rep.get("nearest_15m_nodes", "")
    parts = [p for p in (f"[{bias}] {gen}".strip(), nodes_15) if p]
    return " | ".join(parts)


def build_ab_comparison(eval_no_liq: dict[str, Any], eval_with_liq: dict[str, Any]) -> dict[str, Any]:
    """Compare matched scenarios (by timestamp_utc) between 2-subagent no-liq and 3-subagent with-liq runs."""
    no_by_ts = {s["timestamp_utc"]: s for s in (eval_no_liq.get("scenarios") or []) if s.get("timestamp_utc")}
    with_by_ts = {s["timestamp_utc"]: s for s in (eval_with_liq.get("scenarios") or []) if s.get("timestamp_utc")}
    matched_ts = sorted(set(no_by_ts) & set(with_by_ts))
    matched = [(no_by_ts[ts], with_by_ts[ts]) for ts in matched_ts]

    liq_sources = {s_with.get("liquidation_source") for _, s_with in matched if s_with.get("liquidation_source")}
    liq_source = _aggregate_liquidation_source(liq_sources) if liq_sources else eval_with_liq.get("liquidation_source", "UNKNOWN")

    strategies_out: dict[str, Any] = {}
    flip_attribution: list[dict[str, Any]] = []
    matched_rows: list[dict[str, Any]] = []

    for s_no, s_with in matched:
        liq_rep = (s_with.get("subagents") or {}).get("liquidation_heatmap")
        matched_rows.append({
            "scenario_id": s_with.get("scenario_id") or s_no.get("scenario_id"),
            "timestamp_utc": s_with["timestamp_utc"],
            "t_ms": s_with.get("t_ms") or s_no.get("t_ms"),
            "regime": s_with.get("regime") or s_no.get("regime", "unknown"),
            "price": s_with.get("price") or s_no.get("price"),
            "atr_15m_pct": s_with.get("atr_15m_pct") or s_no.get("atr_15m_pct"),
            "liquidation_source": s_with.get("liquidation_source", "UNKNOWN"),
            "liq_summary": _format_liq_summary(liq_rep),
            "strategies": {},
        })

    for strat in ("defensive", "greedy"):
        no_pairs = [(s_no["timestamp_utc"], s_no["scenario_id"], (s_no.get("strategies") or {}).get(strat) or {}) for s_no, _ in matched]
        with_pairs = [(s_with["timestamp_utc"], s_with["scenario_id"], (s_with.get("strategies") or {}).get(strat) or {}) for _, s_with in matched]
        no_arm = _summarize_ab_arm(no_pairs)
        with_arm = _summarize_ab_arm(with_pairs)

        flips = 0
        helped = 0
        hurt = 0
        neutral = 0
        cum_no = 0.0
        cum_with = 0.0
        cum_r_series: list[dict[str, Any]] = []

        for idx, (s_no, s_with) in enumerate(matched):
            st_no = (s_no.get("strategies") or {}).get(strat) or {}
            st_with = (s_with.get("strategies") or {}).get(strat) or {}
            o_no = st_no.get("orchestrator") or {}
            o_with = st_with.get("orchestrator") or {}

            v_no = o_no.get("final_verdict", "QUOTA_EXHAUSTED")
            v_with = o_with.get("final_verdict", "QUOTA_EXHAUSTED")
            r_no = round(_outcome_r(st_no), 3)
            r_with = round(_outcome_r(st_with), 3)
            delta_r = round(r_with - r_no, 3)

            cum_no += r_no
            cum_with += r_with
            sid = s_with.get("scenario_id") or s_no.get("scenario_id")
            cum_r_series.append({
                "timestamp_utc": s_with["timestamp_utc"],
                "scenario_id": sid,
                "no_liq_cum_r": round(cum_no, 3),
                "with_liq_cum_r": round(cum_with, 3),
            })

            flipped = v_no != v_with
            if flipped:
                flips += 1
                if delta_r > 1e-9:
                    effect = "HELPED"
                    helped += 1
                elif delta_r < -1e-9:
                    effect = "HURT"
                    hurt += 1
                else:
                    effect = "NEUTRAL"
                    neutral += 1

                flip_attribution.append({
                    "scenario_id": sid,
                    "timestamp_utc": s_with["timestamp_utc"],
                    "regime": s_with.get("regime") or s_no.get("regime", "unknown"),
                    "strategy": strat,
                    "no_liq_verdict": v_no,
                    "with_liq_verdict": v_with,
                    "no_liq_r": r_no,
                    "with_liq_r": r_with,
                    "delta_r": delta_r,
                    "verdict_effect": effect,
                    "liq_summary": matched_rows[idx]["liq_summary"],
                    "no_liq_summary": o_no.get("executive_summary", ""),
                    "with_liq_summary": o_with.get("executive_summary", ""),
                })
            else:
                effect = "UNCHANGED"

            matched_rows[idx]["strategies"][strat] = {
                "no_liq_verdict": v_no,
                "with_liq_verdict": v_with,
                "flipped": flipped,
                "no_liq_action": (st_no.get("outcome") or {}).get("action", "UNKNOWN"),
                "with_liq_action": (st_with.get("outcome") or {}).get("action", "UNKNOWN"),
                "no_liq_result": _outcome_result_label(st_no),
                "with_liq_result": _outcome_result_label(st_with),
                "no_liq_r": r_no,
                "with_liq_r": r_with,
                "delta_r": delta_r,
                "verdict_effect": effect,
                "no_liq_summary": o_no.get("executive_summary", ""),
                "with_liq_summary": o_with.get("executive_summary", ""),
            }

        n_matched = len(matched)
        strategies_out[strat] = {
            "no_liq": no_arm,
            "with_liq": with_arm,
            "delta_avg_r": round(with_arm["avg_r"] - no_arm["avg_r"], 3),
            "delta_total_r": round(with_arm["total_r"] - no_arm["total_r"], 3),
            "verdict_flips": flips,
            "flip_rate_pct": round(flips / n_matched * 100.0, 1) if n_matched else 0.0,
            "helped": helped,
            "hurt": hurt,
            "neutral": neutral,
            "cum_r_series": cum_r_series,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "matched_snapshots": len(matched),
        "window_start_utc": matched[0][1]["timestamp_utc"] if matched else None,
        "window_end_utc": matched[-1][1]["timestamp_utc"] if matched else None,
        "liquidation_source": liq_source,
        "strategies": strategies_out,
        "flip_attribution": flip_attribution,
        "matched_rows": matched_rows,
    }


def _load_timestamps_from(eval_json_path: Path) -> list[int]:
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    timestamps: list[int] = []
    for s in data.get("scenarios") or []:
        if s.get("t_ms") is not None:
            timestamps.append(int(s["t_ms"]))
        elif s.get("timestamp_utc"):
            dt = datetime.fromisoformat(str(s["timestamp_utc"]).replace("Z", "+00:00"))
            timestamps.append(int(dt.timestamp() * 1000))
    return timestamps


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trading agents & tiers on stratified or OOS scenarios.")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--golden", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-calls", type=int, default=60)
    parser.add_argument("--no-liquidation", action="store_true", default=False)
    parser.add_argument("--only-last-days", type=int, default=None)
    parser.add_argument("--split-recent-days", type=int, default=None)
    parser.add_argument("--timestamps-from", type=Path, default=None)
    parser.add_argument("--compare-no-liq", type=Path, default=None)
    parser.add_argument("--compare-with-liq", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "research" / "results" / "synthetic_eval_latest.json")
    args = parser.parse_args()

    if args.compare_no_liq is not None or args.compare_with_liq is not None:
        if args.compare_no_liq is None or args.compare_with_liq is None:
            parser.error("--compare-no-liq and --compare-with-liq must be provided together.")
        eval_no_liq = json.loads(args.compare_no_liq.read_text(encoding="utf-8"))
        eval_with_liq = json.loads(args.compare_with_liq.read_text(encoding="utf-8"))
        ab = build_ab_comparison(eval_no_liq, eval_with_liq)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(ab, indent=2) + "\n", encoding="utf-8")
        d_def = ab["strategies"]["defensive"]
        d_grd = ab["strategies"]["greedy"]
        print(
            f"A/B comparison complete -> {args.out} | matched={ab['matched_snapshots']} "
            f"| def ΔR={d_def['delta_total_r']:+.3f} (flips={d_def['verdict_flips']}) "
            f"| grd ΔR={d_grd['delta_total_r']:+.3f} (flips={d_grd['verdict_flips']})"
        )
        return

    if args.dataset is None:
        parser.error("--dataset is required unless --compare-no-liq and --compare-with-liq are provided.")

    if args.mode == "live":
        dotenv.load_dotenv()

    exact_ts = _load_timestamps_from(args.timestamps_from) if args.timestamps_from is not None else None
    ds = load_dataset(args.dataset)
    result = run_evaluation(
        ds,
        mode=args.mode,
        count=args.count,
        golden=args.golden,
        seed=args.seed,
        max_calls=args.max_calls,
        liquidation_enabled=not args.no_liquidation,
        only_last_days=args.only_last_days,
        split_recent_days=args.split_recent_days,
        exact_timestamps=exact_ts,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Eval ({result['mode']}) complete -> {args.out} | snapshots={len(result['scenarios'])} "
        f"| schema={result['schema_compliance_pct']}% | tier0_vs_tier3={result['layer3_bakeoff']['tier0_vs_tier3_agreement_pct']}% "
        f"| cache_hits={result['cache_hits']} | pending_quota={result['pending_quota_calls']}"
    )


if __name__ == "__main__":
    main()
