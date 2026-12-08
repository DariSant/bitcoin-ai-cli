"""Paired-arm paper-trading experiment runner and idempotent shadow-trade resolver."""

from bisect import bisect_right
from collections.abc import Callable
from datetime import datetime, timezone
import hashlib
import json
import logging
import math
import os
import pathlib
from typing import Any
from zoneinfo import ZoneInfo

from btc_cli import agents, config, data, ledger, storage, trade_operator
from btc_cli.console import console
from btc_cli.quota_router import QuotaCoordinator

ALL_ARMS = ("P", "NL", "RAW", "M", "B")
BASELINE_NAMES = ("trend_4h", "ema_cross", "random", "consensus")


def experiment_dir(experiment_id: str | None = None) -> pathlib.Path:
    """Directory storing paired-arm study artifacts under output_alpha/experiment/<id>."""
    exp_id = experiment_id or config.EXPERIMENT_ID
    return pathlib.Path(config.BASE_DIR) / "experiment" / exp_id


def append_jsonl(path: pathlib.Path, row: dict[str, Any]) -> None:
    """Append one compact JSON object as a line to `path`, creating parents if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    """Read all JSON objects from a JSONL file; returns [] if the file does not exist."""
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as e:
                    raise storage.DamagedRecordError(path, f"invalid JSON on line {line_no}: {e}") from e
                if isinstance(parsed, dict):
                    rows.append(parsed)
    except OSError as e:
        raise storage.DamagedRecordError(path, f"unreadable file: {e}") from e
    return rows


def _arm_m_state_path(exp_dir: pathlib.Path) -> pathlib.Path:
    return exp_dir / "arm_m_state.json"


def _pt_day_and_slot(now_utc: datetime) -> tuple[str, int]:
    pt_dt = now_utc.astimezone(ZoneInfo(config.QUOTA_RESET_TIMEZONE))
    day_key = pt_dt.strftime("%Y-%m-%d")
    slot_idx = (pt_dt.hour * 60 + pt_dt.minute) // 30
    return day_key, slot_idx


def load_arm_m_state(exp_dir: pathlib.Path, now_utc: datetime) -> dict[str, Any]:
    """Load arm M daily pacing state, resetting counters at Pacific Time quota midnight."""
    day_key, _ = _pt_day_and_slot(now_utc)
    path = _arm_m_state_path(exp_dir)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and raw.get("date_pt") == day_key:
                counts = {str(k): int(v) for k, v in dict(raw.get("counts", {})).items()}
                return {
                    "date_pt": day_key,
                    "counts": counts,
                    "cycles_run": int(raw.get("cycles_run", 0)),
                }
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as e:
            logging.warning(f"Could not read arm_m_state.json ({e}); resetting for current PT day")
    return {"date_pt": day_key, "counts": {}, "cycles_run": 0}


def select_arm_m_model(
    exp_dir: pathlib.Path,
    now_utc: datetime,
    coordinator: QuotaCoordinator,
) -> str | None:
    """Return the arm M model to run this cycle if pacing & daily budget allow, else None."""
    if "M" not in config.EXPERIMENT_ARMS:
        return None
    budget = int(config.EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL)
    models = [m for m in config.EXPERIMENT_ARM_M_MODELS if m]
    total_daily_cycles = sum(budget // 2 for _ in models)
    if budget < 2 or not models or total_daily_cycles <= 0:
        return None

    state = load_arm_m_state(exp_dir, now_utc)
    _, slot_idx = _pt_day_and_slot(now_utc)
    allowed_so_far = math.ceil((slot_idx + 1) * total_daily_cycles / 48)
    if state["cycles_run"] >= allowed_so_far:
        return None

    counts = state["counts"]
    eligible = [
        m for m in models
        if counts.get(m, 0) + 2 <= budget and not coordinator.is_exhausted(m, now_utc)
    ]
    if not eligible:
        return None
    return min(eligible, key=lambda m: (counts.get(m, 0), models.index(m)))


def _record_arm_m_usage(exp_dir: pathlib.Path, now_utc: datetime, model: str, calls_made: int) -> None:
    if calls_made <= 0:
        return
    exp_dir.mkdir(parents=True, exist_ok=True)
    state = load_arm_m_state(exp_dir, now_utc)
    counts = dict(state["counts"])
    counts[model] = counts.get(model, 0) + calls_made
    state["counts"] = counts
    state["cycles_run"] = int(state["cycles_run"]) + 1
    storage.write_json_atomic(_arm_m_state_path(exp_dir), state)


def evaluate_baselines(
    data_4h: dict[str, Any],
    data_15m: dict[str, Any],
    tech_report: dict[str, Any],
    vol_report: dict[str, Any],
    experiment_id: str,
    cycle_id: str,
) -> dict[str, str]:
    """Evaluate all pure-Python arm B baselines on identical market & analyst state."""
    e34_4h = float(data_4h["ema_34"])
    e89_4h = float(data_4h["ema_89"])
    e144_4h = float(data_4h["ema_144"])
    if e34_4h > e89_4h > e144_4h:
        trend_4h = "GO LONG"
    elif e34_4h < e89_4h < e144_4h:
        trend_4h = "GO SHORT"
    else:
        trend_4h = "SIT ON HANDS"

    e34_15m = float(data_15m["ema_34"])
    e89_15m = float(data_15m["ema_89"])
    price = float(data_15m["price"])
    if e34_15m > e89_15m and price > e144_4h:
        ema_cross = "GO LONG"
    elif e34_15m < e89_15m and price < e144_4h:
        ema_cross = "GO SHORT"
    else:
        ema_cross = "SIT ON HANDS"

    digest = hashlib.sha256(f"{experiment_id}:{cycle_id}".encode("utf-8")).digest()
    seeded_random = "GO LONG" if (digest[0] & 1) == 0 else "GO SHORT"

    bull_biases = {"BULLISH", "STRONGLY_BULLISH"}
    bear_biases = {"BEARISH", "STRONGLY_BEARISH"}
    tech_bias = str(tech_report.get("bias", ""))
    vol_bias = str(vol_report.get("bias", ""))
    if tech_bias in bull_biases and vol_bias in bull_biases:
        consensus = "GO LONG"
    elif tech_bias in bear_biases and vol_bias in bear_biases:
        consensus = "GO SHORT"
    else:
        consensus = "SIT ON HANDS"

    return {
        "B:trend_4h": trend_4h,
        "B:ema_cross": ema_cross,
        "B:random": seeded_random,
        "B:consensus": consensus,
    }


def evaluate_shadow_order(
    verdict: str,
    current_price: float,
    data_4h: dict[str, Any],
    data_15m: dict[str, Any],
    targets: dict[str, Any],
    now_utc: datetime,
    symbol: str,
    exchange_id: str,
) -> tuple[str, str | None, dict[str, Any] | None]:
    """Run a verdict through the Python Operator at fixed reference equity for shadow scoring."""
    if verdict == "SIT ON HANDS":
        return "SIT_ON_HANDS", None, None

    if verdict not in ("GO LONG", "GO SHORT"):
        return "REJECTED", "INVALID_VERDICT", None

    chosen = trade_operator.select_target(targets, verdict)
    if chosen is None:
        return "REJECTED", "NO_VALID_TARGET_FOR_SIDE", None

    threat_level = float(data_15m["calculated_support"] if verdict == "GO LONG" else data_15m["calculated_resistance"])
    magnet_target = float(chosen["price"])
    order = trade_operator.compute_order(
        verdict,
        current_price,
        float(data_15m["atr_14"]),
        threat_level,
        magnet_target,
        atr_4h=float(data_4h["atr_14"]),
        equity_usd=config.ACCOUNT_BALANCE_USDT,
    )
    if order is None or not order.valid:
        reason = order.rejection_reason if order and order.rejection_reason else "INVALID_DIRECTION_OR_TARGET"
        return "REJECTED", reason, None

    op_report = trade_operator.build_operator_report(current_price, order)
    trade = {
        "symbol": symbol,
        "status": "OPEN",
        "verdict": verdict,
        "entry_timestamp": now_utc.timestamp(),
        "entry_time_utc": storage.utc_iso(now_utc),
        **op_report,
        "target_label": chosen.get("label"),
        "exchange": exchange_id,
        "market_type": config.MARKET_TYPE,
        "strategy_version": config.STRATEGY_VERSION,
    }
    return "SHADOW_OPEN", None, trade


def _decision_row(
    *,
    cycle_id: str,
    now_utc: datetime,
    exp_id: str,
    symbol: str,
    arm: str,
    strategy: str,
    model: str | None,
    verdict: str | None,
    action: str,
    rejection_reason: str | None,
    trade: dict[str, Any] | None,
    orchestrator_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "decision_id": f"{cycle_id}:{arm}:{strategy}",
        "cycle_id": cycle_id,
        "timestamp_utc": storage.utc_iso(now_utc),
        "experiment_id": exp_id,
        "strategy_version": config.STRATEGY_VERSION,
        "symbol": symbol,
        "arm": arm,
        "strategy": strategy,
        "model": model,
        "verdict": verdict,
        "action": action,
        "rejection_reason": rejection_reason,
        "trade": trade,
        "orchestrator_report": orchestrator_report,
    }


def _run_llm_orchestrator_arm(
    *,
    arm: str,
    strategy: str,
    client: Any,
    coordinator: QuotaCoordinator,
    models: tuple[str, ...],
    tech_report: dict[str, Any],
    vol_report: dict[str, Any],
    liq_report: dict[str, Any] | None,
    raw_liq_data: dict[str, Any] | None,
    current_price: float,
    targets: dict[str, Any],
    data_4h: dict[str, Any],
    data_15m: dict[str, Any],
    now_utc: datetime,
    symbol: str,
    exchange_id: str,
    exp_id: str,
    cycle_id: str,
) -> tuple[dict[str, Any], bool]:
    """Run one LLM arm Orchestrator call and convert its verdict into a shadow decision row.

    Returns (decision_row, made_api_call).
    """
    role = f"orchestrator_{strategy}"
    prompt = agents.build_skill_orchestrator_prompt(
        strategy,
        tech_report,
        vol_report,
        liq_report,
        current_price,
        candidate_targets=targets,
        raw_liq_data=raw_liq_data,
    )
    text, model_used = agents.query_llm_pinned(
        client,
        prompt,
        agents.OrchestratorSchema,
        role,
        models,
        coordinator,
        ticker=symbol,
        now_utc=now_utc,
    )
    made_call = model_used is not None
    if text is None or model_used is None:
        return (
            _decision_row(
                cycle_id=cycle_id, now_utc=now_utc, exp_id=exp_id, symbol=symbol,
                arm=arm, strategy=strategy, model=None, verdict=None,
                action="SKIPPED_ERROR", rejection_reason="MODEL_UNAVAILABLE", trade=None,
            ),
            False,
        )

    try:
        orch_report = agents.parse_reply(text, agents.OrchestratorSchema, f"{arm}:{role}")
    except agents.InvalidReplyError as e:
        logging.error(f"Experiment {arm} ({strategy}) invalid reply ({e.reason}). Raw: {e.raw}")
        return (
            _decision_row(
                cycle_id=cycle_id, now_utc=now_utc, exp_id=exp_id, symbol=symbol,
                arm=arm, strategy=strategy, model=model_used, verdict=None,
                action="SKIPPED_ERROR", rejection_reason=f"INVALID_REPLY:{e.reason}", trade=None,
            ),
            made_call,
        )

    verdict = orch_report.get("final_verdict", "SIT ON HANDS")
    action, reason, trade = evaluate_shadow_order(
        verdict, current_price, data_4h, data_15m, targets, now_utc, symbol, exchange_id,
    )
    return (
        _decision_row(
            cycle_id=cycle_id, now_utc=now_utc, exp_id=exp_id, symbol=symbol,
            arm=arm, strategy=strategy, model=model_used, verdict=verdict,
            action=action, rejection_reason=reason, trade=trade, orchestrator_report=orch_report,
        ),
        made_call,
    )


def run_experiment_arms(
    *,
    client: Any,
    coordinator: QuotaCoordinator,
    now_utc: datetime,
    symbol: str,
    exchange_id: str,
    current_price: float,
    data_4h: dict[str, Any],
    data_15m: dict[str, Any],
    liq_15m: dict[str, Any],
    liq_4h: dict[str, Any],
    targets: dict[str, Any],
    tech_report: dict[str, Any],
    vol_report: dict[str, Any],
    liq_report: dict[str, Any],
    arm_p_results: dict[str, tuple[dict[str, Any] | None, str | None]],
    models_used: dict[str, str],
) -> str:
    """Record the gated cycle snapshot and execute paired experiment arms (P, NL, RAW, M, B).

    Returns the generated `cycle_id`.
    """
    exp_id = config.EXPERIMENT_ID
    exp_dir = experiment_dir(exp_id)
    exp_dir.mkdir(parents=True, exist_ok=True)
    cycle_id = f"{now_utc.astimezone(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{storage.sanitize_symbol(symbol, '')}"

    cycle_record = {
        "cycle_id": cycle_id,
        "timestamp_utc": storage.utc_iso(now_utc),
        "symbol": symbol,
        "exchange": exchange_id,
        "market_type": config.MARKET_TYPE,
        "strategy_version": config.STRATEGY_VERSION,
        "experiment_id": exp_id,
        "current_price": current_price,
        "data_4h": data_4h,
        "data_15m": data_15m,
        "liq_15m": liq_15m,
        "liq_4h": liq_4h,
        "targets": targets,
        "tech_report": tech_report,
        "vol_report": vol_report,
        "liq_report": liq_report,
        "models_used": dict(models_used),
    }
    append_jsonl(exp_dir / "cycles.jsonl", cycle_record)

    decisions_path = exp_dir / "decisions.jsonl"
    arms = config.EXPERIMENT_ARMS
    control_models = (config.EXPERIMENT_CONTROL_MODEL, config.EXPERIMENT_CONTROL_FALLBACK_MODEL)

    # Arm P: already computed for defensive & greedy during the main pipeline run
    if "P" in arms:
        for strategy in ("defensive", "greedy"):
            orch_report, model_used = arm_p_results.get(strategy, (None, None))
            if orch_report is None:
                row = _decision_row(
                    cycle_id=cycle_id, now_utc=now_utc, exp_id=exp_id, symbol=symbol,
                    arm="P", strategy=strategy, model=model_used, verdict=None,
                    action="SKIPPED_ERROR", rejection_reason="MODEL_OR_REPLY_ERROR", trade=None,
                )
            else:
                verdict = orch_report.get("final_verdict", "SIT ON HANDS")
                action, reason, trade = evaluate_shadow_order(
                    verdict, current_price, data_4h, data_15m, targets, now_utc, symbol, exchange_id,
                )
                row = _decision_row(
                    cycle_id=cycle_id, now_utc=now_utc, exp_id=exp_id, symbol=symbol,
                    arm="P", strategy=strategy, model=model_used, verdict=verdict,
                    action=action, rejection_reason=reason, trade=trade, orchestrator_report=orch_report,
                )
            append_jsonl(decisions_path, row)

    # Arm NL (no liquidation) and Arm RAW (raw liquidation data, no subagent 3 report)
    raw_liq_bundle = {"15m_Liquidation_Map": liq_15m, "4h_Liquidation_Map": liq_4h}
    for arm_name, use_raw in (("NL", False), ("RAW", True)):
        if arm_name not in arms:
            continue
        for strategy in ("defensive", "greedy"):
            row, _ = _run_llm_orchestrator_arm(
                arm=arm_name,
                strategy=strategy,
                client=client,
                coordinator=coordinator,
                models=control_models,
                tech_report=tech_report,
                vol_report=vol_report,
                liq_report=None,
                raw_liq_data=raw_liq_bundle if use_raw else None,
                current_price=current_price,
                targets=targets,
                data_4h=data_4h,
                data_15m=data_15m,
                now_utc=now_utc,
                symbol=symbol,
                exchange_id=exchange_id,
                exp_id=exp_id,
                cycle_id=cycle_id,
            )
            append_jsonl(decisions_path, row)

    # Arm M: premium model arm (paced over 24h, never falls back to Flash-Lite)
    chosen_m = select_arm_m_model(exp_dir, now_utc, coordinator)
    if chosen_m is not None:
        m_calls = 0
        for strategy in ("defensive", "greedy"):
            row, made_call = _run_llm_orchestrator_arm(
                arm="M",
                strategy=strategy,
                client=client,
                coordinator=coordinator,
                models=(chosen_m,),
                tech_report=tech_report,
                vol_report=vol_report,
                liq_report=liq_report,
                raw_liq_data=None,
                current_price=current_price,
                targets=targets,
                data_4h=data_4h,
                data_15m=data_15m,
                now_utc=now_utc,
                symbol=symbol,
                exchange_id=exchange_id,
                exp_id=exp_id,
                cycle_id=cycle_id,
            )
            if made_call:
                m_calls += 1
            append_jsonl(decisions_path, row)
        _record_arm_m_usage(exp_dir, now_utc, chosen_m, m_calls)

    # Arm B: pure-Python deterministic baselines (0 AI calls)
    if "B" in arms:
        baselines = evaluate_baselines(data_4h, data_15m, tech_report, vol_report, exp_id, cycle_id)
        for arm_name, verdict in baselines.items():
            action, reason, trade = evaluate_shadow_order(
                verdict, current_price, data_4h, data_15m, targets, now_utc, symbol, exchange_id,
            )
            row = _decision_row(
                cycle_id=cycle_id, now_utc=now_utc, exp_id=exp_id, symbol=symbol,
                arm=arm_name, strategy="baseline", model="python", verdict=verdict,
                action=action, rejection_reason=reason, trade=trade,
            )
            append_jsonl(decisions_path, row)

    console.print(f"[dim]Experiment cycle recorded: {cycle_id} (arms={','.join(arms)}, M={chosen_m or 'skipped'})[/dim]")
    return cycle_id


def _forward_4h_metrics(
    trade: dict[str, Any],
    candles_1m: list[list],
    candle_ts: list[int],
    now_ms: int,
) -> tuple[float | None, bool | None]:
    """Compute 4-hour forward return (%) and directional hit boolean from 1m candles."""
    entry_price = float(trade.get("entry_price") or 0.0)
    if entry_price <= 0 or not candles_1m:
        return None, None
    entry_ms = ledger.trade_entry_ms(trade)
    horizon_ms = entry_ms + 4 * 3_600_000
    if now_ms < horizon_ms:
        return None, None

    idx = bisect_right(candle_ts, horizon_ms) - 1
    if idx < 0:
        return None, None
    bar_ts = candle_ts[idx]
    if bar_ts < horizon_ms - 120_000:
        return None, None
    price_4h = float(candles_1m[idx][4])
    ret_pct = round((price_4h - entry_price) / entry_price * 100.0, 4)
    verdict = trade.get("verdict")
    if verdict == "GO LONG":
        hit = price_4h > entry_price
    elif verdict == "GO SHORT":
        hit = price_4h < entry_price
    else:
        hit = None
    return ret_pct, hit


def resolve_shadow_trades(
    *,
    experiment_id: str | None = None,
    symbol: str | None = None,
    exchange_id: str | None = None,
    now_ms: int | None = None,
    candle_fetcher: Callable[[str, int, int], list[list]] | None = None,
    tick_fetcher: Callable[[str, int], list[dict] | None] | None = None,
    funding_fetcher: Callable[[str, int, int], list[dict]] | None = None,
) -> dict[str, int]:
    """Resolve all pending SHADOW_OPEN decisions once using batched 1m + tick + funding fetches."""
    exp_id = experiment_id or config.EXPERIMENT_ID
    exp_dir = experiment_dir(exp_id)
    decisions_path = exp_dir / "decisions.jsonl"
    resolved_path = exp_dir / "resolved.jsonl"

    decisions = read_jsonl(decisions_path)
    existing_resolved = read_jsonl(resolved_path)
    resolved_ids = {str(r["decision_id"]) for r in existing_resolved if "decision_id" in r}

    pending: list[dict[str, Any]] = []
    already_resolved = 0
    for d in decisions:
        if d.get("action") != "SHADOW_OPEN" or not isinstance(d.get("trade"), dict):
            continue
        if symbol and d.get("symbol") != symbol:
            continue
        did = str(d.get("decision_id", ""))
        if did in resolved_ids:
            already_resolved += 1
        else:
            pending.append(d)

    if not pending:
        return {
            "checked": 0,
            "newly_resolved": 0,
            "still_open": 0,
            "already_resolved": already_resolved,
        }

    active_exchange = exchange_id or config.EXCHANGE_ID
    effective_now_ms = int(datetime.now(timezone.utc).timestamp() * 1000) if now_ms is None else int(now_ms)
    resolved_at_utc = storage.utc_iso(datetime.now(timezone.utc))

    by_symbol: dict[str, list[dict[str, Any]]] = {}
    for d in pending:
        by_symbol.setdefault(str(d["symbol"]), []).append(d)

    newly_resolved = 0
    still_open = 0

    for sym, group in sorted(by_symbol.items()):
        min_entry_ms = min(ledger.trade_entry_ms(d["trade"]) for d in group)
        min_minute_ms = (min_entry_ms // 60_000) * 60_000

        raw_candles = (
            candle_fetcher(sym, min_minute_ms, effective_now_ms)
            if candle_fetcher is not None
            else data.fetch_1m_candles_since(sym, min_minute_ms, now_ms=effective_now_ms, exchange_id=active_exchange)
        )
        candles_sorted = sorted(raw_candles, key=lambda r: int(r[0]))
        candle_ts = [int(r[0]) for r in candles_sorted]

        funding_rates = (
            funding_fetcher(sym, min_entry_ms, effective_now_ms)
            if funding_fetcher is not None
            else data.fetch_funding_payments(sym, min_entry_ms, effective_now_ms, exchange_id=active_exchange)
        )
        tick_cache: dict[int, list[dict] | None] = {}

        for d in group:
            trade = d["trade"]
            entry_ms = ledger.trade_entry_ms(trade)
            entry_minute_ms = (entry_ms // 60_000) * 60_000
            start_i = bisect_right(candle_ts, entry_minute_ms - 1)
            deadline_ms = entry_ms + config.MAX_HOLD_HOURS * 3_600_000
            end_i = bisect_right(candle_ts, deadline_ms + 60_000)
            slice_1m = candles_sorted[start_i:end_i]

            ambiguous = ledger.ambiguous_minutes(trade, slice_1m)
            ticks_by_minute: dict[int, list[dict] | None] = {}
            for m_ts in ambiguous:
                if m_ts not in tick_cache:
                    tick_cache[m_ts] = (
                        tick_fetcher(sym, m_ts)
                        if tick_fetcher is not None
                        else data.fetch_minute_ticks(sym, m_ts, exchange_id=active_exchange)
                    )
                ticks_by_minute[m_ts] = tick_cache[m_ts]

            res = ledger.resolve_trade(
                trade,
                slice_1m,
                ticks_by_minute=ticks_by_minute,
                funding_rates=funding_rates,
                now_ms=effective_now_ms,
            )
            if res is None:
                still_open += 1
                continue

            ret_4h_pct, dir_hit_4h = _forward_4h_metrics(trade, candles_sorted, candle_ts, effective_now_ms)
            close_dt = datetime.fromtimestamp(res.close_timestamp, tz=timezone.utc)
            row = {
                "decision_id": d["decision_id"],
                "cycle_id": d["cycle_id"],
                "timestamp_utc": d["timestamp_utc"],
                "experiment_id": exp_id,
                "strategy_version": d.get("strategy_version", config.STRATEGY_VERSION),
                "symbol": sym,
                "arm": d["arm"],
                "strategy": d["strategy"],
                "verdict": d.get("verdict"),
                "result": res.result,
                "exit_price": res.exit_price,
                "pnl_net": res.pnl_net,
                "r_multiple": res.r_multiple,
                "resolution_method": res.resolution_method,
                "close_time_utc": storage.utc_iso(close_dt),
                "mae_pct": res.mae_pct,
                "mfe_pct": res.mfe_pct,
                "ret_4h_pct": ret_4h_pct,
                "dir_hit_4h": dir_hit_4h,
                "resolved_at_utc": resolved_at_utc,
            }
            append_jsonl(resolved_path, row)
            resolved_ids.add(str(d["decision_id"]))
            newly_resolved += 1

    return {
        "checked": len(pending),
        "newly_resolved": newly_resolved,
        "still_open": still_open,
        "already_resolved": already_resolved,
    }
