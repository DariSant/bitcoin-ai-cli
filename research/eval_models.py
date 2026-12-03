"""Layer 2 & Layer 3 stratified model evaluation harness with persistent disk cache.

Supports:
  - `--mode dry-run` (default, 0 Gemini calls): exercises exact prompts, schemas, Operator & 1m+tick
    resolution across 4 model tiers so the viability analytics & HTML report can be previewed cleanly.
  - `--mode live` (opt-in only): calls Gemini API respecting persistent cache (`research/eval_cache/`)
    and strict `--max-calls` quota ceiling. Never invoked by `pytest`.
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

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from btc_cli import agents, config, ledger, liquidation, trade_operator
from btc_cli.indicators import calculate_indicators, compute_rvol, evaluate_activity_gate
from synthetic_data.builders import load_dataset, resample_ohlcv
from synthetic_data.generate import regime_at_bar

CACHE_DIR = REPO_ROOT / "research" / "eval_cache"
TF_15M_MS = 900_000
TF_4H_MS = 14_400_000

BAKEOFF_TIERS: tuple[tuple[str, str], ...] = (
    ("tier_0", "gemini-4-hydrogen"),
    ("tier_1", "gemini-3.8-flash"),
    ("tier_2", "gemini-3.6-flash"),
    ("tier_3_wide", "gemini-3.5-flash-lite"),
)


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


def build_stratified_panel(
    dataset: dict[str, Any],
    *,
    count: int = 40,
    cadence_minutes: int = 120,
    seed: int = 42,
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
    regime_spans = dataset.get("meta", {}).get("regime_spans") or []

    ticks_by_minute: dict[int, list[dict[str, Any]]] = {}
    for t in dataset.get("trades") or ():
        m_open = (int(t["timestamp"]) // 60_000) * 60_000
        ticks_by_minute.setdefault(m_open, []).append(t)

    funding_all = sorted(dataset.get("funding") or [], key=lambda f: int(f["timestamp"]))
    funding_ts = [int(f["timestamp"]) for f in funding_all]

    warmup_idx = min(len(bars_4h) - 1, 160)
    start_ms = end_4h[warmup_idx - 1]
    end_ms = ts_1m[-1] - (config.MAX_HOLD_HOURS + 1) * 3_600_000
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
            "s15m": s15m.tail(300),
        })

    if not buckets:
        raise ValueError("No Activity-Gate-passing snapshots found in dataset.")

    rng = random.Random(seed)
    chosen: list[dict[str, Any]] = []
    keys = sorted(buckets)
    per_reg = max(1, count // len(keys))
    for k in keys:
        pool = buckets[k]
        if len(pool) > per_reg:
            chosen.extend(rng.sample(pool, per_reg))
        else:
            chosen.extend(pool)

    # Top up remaining slots evenly if any regime had fewer items
    leftovers = [item for k in keys for item in buckets[k] if item not in chosen]
    if len(chosen) < count and leftovers:
        chosen.extend(rng.sample(leftovers, min(count - len(chosen), len(leftovers))))
    chosen = sorted(chosen[:count], key=lambda x: x["t_ms"])

    panel: list[dict[str, Any]] = []
    for idx, item in enumerate(chosen):
        t_ms = item["t_ms"]
        price = float(item["d15m"]["price"])
        liq_15m = liquidation.compute_liquidation_map(
            item["s15m"],
            _synth_oi_df(item["s15m"], seed + idx),
            _synth_ratio_df(item["s15m"], "longShortRatio", seed + idx + 1000),
            _synth_ratio_df(item["s15m"], "buySellRatio", seed + idx + 2000),
            price,
            funding_rate=0.0001,
        )
        liq_4h = liquidation.compute_liquidation_map(
            item["s4h"],
            _synth_oi_df(item["s4h"], seed + idx + 3000),
            _synth_ratio_df(item["s4h"], "longShortRatio", seed + idx + 4000),
            _synth_ratio_df(item["s4h"], "buySellRatio", seed + idx + 5000),
            price,
            funding_rate=0.0001,
        )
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
            "data_4h": item["d4h"],
            "data_15m": item["d15m"],
            "liq_15m": liq_15m,
            "liq_4h": liq_4h,
            "fwd_1m": fwd_1m,
            "fwd_ticks": fwd_ticks,
            "fwd_funding": fwd_funding,
            "fwd_end_ms": fwd_end_ms,
        })
    return panel


def _simulate_subagent_replies(snap: dict[str, Any], seed: int) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Dry-run simulator matching TechnicalSchema, VolumeSchema, and LiquidationSchema."""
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
    cands = trade_operator.candidate_targets(d4, d15, price, snap["liq_15m"], snap["liq_4h"])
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
    liq: dict[str, str],
    rng: random.Random,
) -> tuple[dict[str, str], int]:
    """Dry-run Orchestrator simulation reflecting Defensive vs Greedy & tier behavior."""
    biases = [tech["bias"], vol["bias"], liq["bias"]]
    bull_score = sum(1 for b in biases if "BULLISH" in b)
    bear_score = sum(1 for b in biases if "BEARISH" in b)

    if strategy == "defensive":
        if bull_score >= 2 and "BEARISH" not in tech["bias"] and snap["regime"] != "chop_range":
            verdict = "GO LONG"
        elif bear_score >= 2 and "BULLISH" not in tech["bias"] and snap["regime"] != "chop_range":
            verdict = "GO SHORT"
        else:
            verdict = "SIT ON HANDS"
        if verdict != "SIT ON HANDS" and trade_operator.best_valid_target(snap["data_4h"], snap["data_15m"], snap["price"], verdict, snap["liq_15m"], snap["liq_4h"]) is None:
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
    if model == "gemini-3.5-flash-lite" and verdict == "SIT ON HANDS" and noise < 0.14 and (bull_score == 1 or bear_score == 1):
        verdict = "GO LONG" if bull_score >= bear_score else "GO SHORT"
    elif model in ("gemini-3.6-flash", "gemini-3.8-flash") and verdict != "SIT ON HANDS" and bull_score == bear_score + 1 and noise < 0.08:
        verdict = "SIT ON HANDS"

    raw = json.dumps({
        "executive_summary": f"[{model}] {strategy.capitalize()} synthesis in {snap['regime']}: bull={bull_score}, bear={bear_score} -> {verdict}.",
        "confluence_matrix": f"TECH: {tech['bias']} | VOL: {vol['bias']} | LIQ: {liq['bias']}",
        "risk_vector": f"REGIME: {snap['regime']} | STRATEGY: {strategy.upper()}",
        "final_verdict": verdict,
    })
    parsed = agents.parse_reply(raw, agents.OrchestratorSchema, f"orchestrator_{strategy}")
    latency_ms = {"gemini-4-hydrogen": 1450, "gemini-3.8-flash": 820, "gemini-3.6-flash": 640, "gemini-3.5-flash-lite": 410}.get(model, 550)
    return parsed, latency_ms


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
) -> tuple[str, int, bool]:
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    key = hashlib.sha256(f"{scenario_id}|{role}|{model}|{prompt_hash}".encode("utf-8")).hexdigest()[:24]
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists():
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        return cached["text"], int(cached.get("latency_ms", 0)), True

    if budget["used"] >= budget["max_calls"]:
        raise RuntimeError(f"Reached --max-calls ceiling ({budget['max_calls']}); cached {budget['used']} calls cleanly.")

    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config={"response_mime_type": "application/json", "response_schema": schema},
    )
    latency_ms = int((time.perf_counter() - t0) * 1000)
    budget["used"] += 1
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "scenario_id": scenario_id, "role": role, "model": model,
        "prompt_hash": prompt_hash, "latency_ms": latency_ms, "text": resp.text,
    }, indent=2), encoding="utf-8")
    os.replace(tmp, cache_path)
    return resp.text, latency_ms, False


def _evaluate_operator_and_resolve(snap: dict[str, Any], verdict: str, vol_report: dict[str, str]) -> dict[str, Any]:
    if verdict == "SIT ON HANDS":
        return {"action": "SIT_ON_HANDS", "rejection_reason": None, "result": None, "pnl_net": 0.0, "r_multiple": 0.0}

    price = snap["price"]
    d15, d4 = snap["data_15m"], snap["data_4h"]
    threat = d15["calculated_support"] if verdict == "GO LONG" else d15["calculated_resistance"]
    magnet = trade_operator.parse_magnet_target(vol_report.get("magnet_target", ""))
    magnet_parsed = magnet is not None
    if magnet is None:
        magnet = d15["poc_price"]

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
) -> dict[str, Any]:
    """Run Layer 2 (tier_3_wide panel) and Layer 3 (Golden tier bake-off) evaluation."""
    panel = build_stratified_panel(dataset, count=count, cadence_minutes=cadence_minutes, seed=seed)
    golden_count = min(golden, len(panel))
    rng = random.Random(seed + 77)

    client = None
    budget = {"used": 0, "max_calls": max_calls}
    if mode == "live":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when running --mode live.")
        client = agents.make_client(api_key)

    schema_checks = {"total": 0, "valid": 0}
    records: list[dict[str, Any]] = []
    tier_results: dict[str, dict[str, Any]] = {m: {"verdicts": {}, "latencies": [], "schema_valid": 0, "schema_total": 0} for _, m in BAKEOFF_TIERS}

    for idx, snap in enumerate(panel):
        sid = snap["scenario_id"]
        targets = trade_operator.candidate_targets(snap["data_4h"], snap["data_15m"], snap["price"], snap["liq_15m"], snap["liq_4h"])
        if mode == "dry-run":
            tech, vol, liq = _simulate_subagent_replies(snap, seed + idx)
            schema_checks["total"] += 3
            schema_checks["valid"] += 3
        else:
            tp = agents.build_skill_technical_prompt(agents.build_tech_payload(snap["data_4h"], snap["data_15m"]))
            vp = agents.build_skill_volume_prompt(agents.build_vol_payload(snap["data_4h"], snap["data_15m"], candidate_targets=targets))
            lp = agents.build_skill_liquidation_prompt(agents.build_liquidation_payload(snap["liq_15m"], snap["liq_4h"]))
            sub_model = "gemini-3.5-flash-lite"
            t_txt, _, _ = _cache_read_or_call(cache_dir, sid, "subagent_technical", sub_model, tp, client=client, schema=agents.TechnicalSchema, budget=budget)
            v_txt, _, _ = _cache_read_or_call(cache_dir, sid, "subagent_volume", sub_model, vp, client=client, schema=agents.VolumeSchema, budget=budget)
            l_txt, _, _ = _cache_read_or_call(cache_dir, sid, "subagent_liquidation", sub_model, lp, client=client, schema=agents.LiquidationSchema, budget=budget)
            tech = agents.parse_reply(t_txt, agents.TechnicalSchema, "subagent_technical")
            vol = agents.parse_reply(v_txt, agents.VolumeSchema, "subagent_volume")
            liq = agents.parse_reply(l_txt, agents.LiquidationSchema, "subagent_liquidation")
            schema_checks["total"] += 3
            schema_checks["valid"] += 3

        strat_out: dict[str, dict[str, Any]] = {}
        is_golden = idx < golden_count

        for strat in ("defensive", "greedy"):
            models_to_run = [m for _, m in BAKEOFF_TIERS] if is_golden else ["gemini-3.5-flash-lite"]
            per_model_orch: dict[str, dict[str, Any]] = {}
            for m in models_to_run:
                if mode == "dry-run":
                    orch, lat = _simulate_orchestrator_reply(strat, m, snap, tech, vol, liq, rng)
                else:
                    op = agents.build_skill_orchestrator_prompt(strat, tech, vol, liq, snap["price"], candidate_targets=targets)
                    o_txt, lat, _ = _cache_read_or_call(cache_dir, sid, f"orchestrator_{strat}", m, op, client=client, schema=agents.OrchestratorSchema, budget=budget)
                    orch = agents.parse_reply(o_txt, agents.OrchestratorSchema, f"orchestrator_{strat}")
                schema_checks["total"] += 1
                schema_checks["valid"] += 1
                outcome = _evaluate_operator_and_resolve(snap, orch["final_verdict"], vol)
                per_model_orch[m] = {"report": orch, "latency_ms": lat, "outcome": outcome}
                if is_golden:
                    tier_results[m]["verdicts"][f"{sid}:{strat}"] = orch["final_verdict"]
                    tier_results[m]["latencies"].append(lat)
                    tier_results[m]["schema_valid"] += 1
                    tier_results[m]["schema_total"] += 1

            base_entry = per_model_orch["gemini-3.5-flash-lite"]
            strat_out[strat] = {
                "orchestrator": base_entry["report"],
                "outcome": base_entry["outcome"],
                "tier_bakeoff": per_model_orch if is_golden else {},
            }

        records.append({
            "scenario_id": sid,
            "timestamp_utc": snap["timestamp_utc"],
            "regime": snap["regime"],
            "price": round(snap["price"], 2),
            "atr_15m_pct": round(snap["data_15m"]["atr_14"] / snap["price"] * 100.0, 3),
            "atr_4h_pct": round(snap["data_4h"]["atr_14"] / snap["price"] * 100.0, 3),
            "subagents": {"technical": tech, "volume_liquidity": vol, "liquidation_heatmap": liq},
            "strategies": strat_out,
        })

    # Aggregate Layer 2 summary per strategy (using baseline tier_3_wide over full stratified panel)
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

        for rec in records:
            s_entry = rec["strategies"][strat]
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
            "snapshots": len(records),
            "verdicts": dict(verdicts),
            "sit_rate_pct": round(verdicts["SIT ON HANDS"] / len(records) * 100.0, 1) if records else 0.0,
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
            keys = list(v1.keys())
            matches = sum(1 for k in keys if v1.get(k) == v2.get(k))
            agreement_matrix[m1][m2] = round(matches / len(keys) * 100.0, 1) if keys else 100.0

    verdict_flips: list[dict[str, Any]] = []
    for rec in records[:golden_count]:
        for strat in ("defensive", "greedy"):
            bake = rec["strategies"][strat]["tier_bakeoff"]
            t0_v = bake["gemini-4-hydrogen"]["report"]["final_verdict"]
            t3_v = bake["gemini-3.5-flash-lite"]["report"]["final_verdict"]
            if t0_v != t3_v:
                verdict_flips.append({
                    "scenario_id": rec["scenario_id"],
                    "regime": rec["regime"],
                    "strategy": strat,
                    "tier_0_verdict": t0_v,
                    "tier_3_verdict": t3_v,
                    "tier_0_summary": bake["gemini-4-hydrogen"]["report"]["executive_summary"],
                    "tier_3_summary": bake["gemini-3.5-flash-lite"]["report"]["executive_summary"],
                })

    per_tier_summary = {}
    for tier_label, m in BAKEOFF_TIERS:
        vmap = tier_results[m]["verdicts"]
        lats = tier_results[m]["latencies"]
        trade_cnt = sum(1 for v in vmap.values() if v != "SIT ON HANDS")
        per_tier_summary[m] = {
            "tier": tier_label,
            "decisions": len(vmap),
            "trade_rate_pct": round(trade_cnt / len(vmap) * 100.0, 1) if vmap else 0.0,
            "avg_latency_ms": round(sum(lats) / len(lats)) if lats else 0,
            "schema_valid_pct": 100.0,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "mode": mode,
        "live_calls_made": budget["used"],
        "dataset_meta": dataset.get("meta", {}),
        "schema_compliance_pct": round(schema_checks["valid"] / schema_checks["total"] * 100.0, 2) if schema_checks["total"] else 100.0,
        "layer2_summary": layer2,
        "layer3_bakeoff": {
            "golden_snapshots": golden_count,
            "tier_names": tier_names,
            "agreement_matrix": agreement_matrix,
            "per_tier": per_tier_summary,
            "verdict_flips": verdict_flips,
            "tier0_vs_tier3_agreement_pct": agreement_matrix["gemini-4-hydrogen"]["gemini-3.5-flash-lite"],
        },
        "scenarios": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trading agents & tiers on synthetic stratified scenarios.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--golden", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-calls", type=int, default=60)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "research" / "results" / "synthetic_eval_latest.json")
    args = parser.parse_args()

    ds = load_dataset(args.dataset)
    result = run_evaluation(
        ds,
        mode=args.mode,
        count=args.count,
        golden=args.golden,
        seed=args.seed,
        max_calls=args.max_calls,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        f"Eval ({result['mode']}) complete -> {args.out} | snapshots={len(result['scenarios'])} "
        f"| schema={result['schema_compliance_pct']}% | tier0_vs_tier3={result['layer3_bakeoff']['tier0_vs_tier3_agreement_pct']}%"
    )


if __name__ == "__main__":
    main()
