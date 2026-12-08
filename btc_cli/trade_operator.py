"""The Python Operator: entry, stop, target, costs, equity sizing, and reach checks.

Pure: no network, no disk, no printing.
"""

from dataclasses import dataclass

from btc_cli import config


@dataclass(frozen=True)
class OrderCalc:
    """Operator output before rounding. When `valid` is False, `rejection_reason` explains why."""

    valid: bool
    stop_loss: float
    take_profit: float
    risk_reward_ratio: float | None = None
    position_size_usd: float | None = None
    gross_risk_reward_ratio: float | None = None
    cost_in_r: float | None = None
    risk_usd: float | None = None
    leverage_used: float | None = None
    equity_usd: float | None = None
    rejection_reason: str | None = None


def current_equity(history: list[dict], starting_balance: float | None = None) -> float:
    """Compute current equity for a strategy from starting balance + realized net PnL (clamped >= 0)."""
    base = config.ACCOUNT_BALANCE_USDT if starting_balance is None else float(starting_balance)
    realized = 0.0
    for trade in history or ():
        val = trade.get("pnl_net")
        if val is None:
            val = trade.get("pnl_usd", 0.0)
        try:
            realized += float(val)
        except (TypeError, ValueError):
            continue
    return max(0.0, base + realized)


def parse_magnet_target(raw_magnet_string) -> float | None:
    """Read the price from Agent 2's 'TARGET: <price> | DISTANCE: <x>%' text; None if unparsable."""
    try:
        target_section = raw_magnet_string.split('|')[0]
        number_str = target_section.split(':')[1]
        return float(number_str.strip())
    except (IndexError, ValueError, AttributeError):
        return None


def _round_price(price: float) -> float:
    """Round prices sensibly without crushing low-priced symbols to zero."""
    ap = abs(price)
    if ap >= 100:
        return round(price, 2)
    if ap >= 1:
        return round(price, 4)
    return round(price, 6)


def compute_order(
    verdict: str,
    current_price: float,
    atr_14: float,
    threat_level: float,
    magnet_target: float,
    *,
    atr_4h: float | None = None,
    equity_usd: float | None = None,
    risk_pct: float | None = None,
    fee_rate: float | None = None,
    slippage_bps: float | None = None,
    max_leverage: float | None = None,
    min_rr_net: float | None = None,
    max_target_4h_atr: float | None = None,
    max_cost_r: float | None = None,
) -> OrderCalc | None:
    """Operate's ticket math. Returns None for verdicts that are neither GO LONG nor GO SHORT."""
    if verdict not in ("GO LONG", "GO SHORT"):
        return None

    eq = config.ACCOUNT_BALANCE_USDT if equity_usd is None else float(equity_usd)
    rpct = config.RISK_PER_TRADE_PERCENT if risk_pct is None else float(risk_pct)
    fee = config.FEE_RATE if fee_rate is None else float(fee_rate)
    slip = config.SLIPPAGE_BPS if slippage_bps is None else float(slippage_bps)
    max_lev = config.MAX_LEVERAGE if max_leverage is None else float(max_leverage)
    min_rr = config.MIN_RR_NET if min_rr_net is None else float(min_rr_net)
    max_reach = config.MAX_TARGET_4H_ATR if max_target_4h_atr is None else float(max_target_4h_atr)
    max_cost = config.MAX_COST_R if max_cost_r is None else float(max_cost_r)

    min_stop_dist = config.MIN_STOP_ATR * atr_14
    if atr_4h is not None and atr_4h > 0:
        min_stop_dist = max(min_stop_dist, config.MIN_STOP_4H_ATR * atr_4h)

    take_profit = float(magnet_target)
    if verdict == "GO LONG":
        proposed_stop = threat_level - (config.THREAT_BUFFER_ATR * atr_14)
        min_vol_stop = current_price - min_stop_dist
        stop_loss = min(proposed_stop, min_vol_stop)
        if current_price <= 0 or stop_loss >= current_price or take_profit <= current_price:
            return OrderCalc(valid=False, stop_loss=stop_loss, take_profit=take_profit, rejection_reason="INVALID_DIRECTION")
        stop_dist = current_price - stop_loss
        target_dist = take_profit - current_price
    else:
        proposed_stop = threat_level + (config.THREAT_BUFFER_ATR * atr_14)
        min_vol_stop = current_price + min_stop_dist
        stop_loss = max(proposed_stop, min_vol_stop)
        if current_price <= 0 or stop_loss <= current_price or take_profit >= current_price:
            return OrderCalc(valid=False, stop_loss=stop_loss, take_profit=take_profit, rejection_reason="INVALID_DIRECTION")
        stop_dist = stop_loss - current_price
        target_dist = current_price - take_profit

    if atr_4h is not None and atr_4h > 0 and target_dist > max_reach * atr_4h:
        return OrderCalc(valid=False, stop_loss=stop_loss, take_profit=take_profit, rejection_reason="TARGET_TOO_FAR")

    stop_pct = stop_dist / current_price
    rt_cost_rate = 2.0 * (fee + (slip / 10_000.0))
    cost_in_r = rt_cost_rate / stop_pct if stop_pct > 0 else float("inf")
    gross_rr = target_dist / stop_dist
    net_rr = gross_rr - cost_in_r

    if cost_in_r > max_cost:
        return OrderCalc(
            valid=False,
            stop_loss=stop_loss,
            take_profit=take_profit,
            gross_risk_reward_ratio=gross_rr,
            cost_in_r=cost_in_r,
            rejection_reason="COSTS_TOO_HIGH",
        )

    if net_rr < min_rr:
        return OrderCalc(
            valid=False,
            stop_loss=stop_loss,
            take_profit=take_profit,
            gross_risk_reward_ratio=gross_rr,
            cost_in_r=cost_in_r,
            rejection_reason="RR_TOO_LOW",
        )

    if eq <= 0:
        return OrderCalc(
            valid=False,
            stop_loss=stop_loss,
            take_profit=take_profit,
            gross_risk_reward_ratio=gross_rr,
            cost_in_r=cost_in_r,
            equity_usd=eq,
            rejection_reason="ZERO_EQUITY",
        )

    target_risk_usd = eq * (rpct / 100.0)
    raw_notional = target_risk_usd / stop_pct
    position_size_usd = min(raw_notional, eq * max_lev)
    effective_risk_usd = position_size_usd * stop_pct
    leverage_used = position_size_usd / eq

    return OrderCalc(
        valid=True,
        stop_loss=stop_loss,
        take_profit=take_profit,
        risk_reward_ratio=net_rr,
        position_size_usd=position_size_usd,
        gross_risk_reward_ratio=gross_rr,
        cost_in_r=cost_in_r,
        risk_usd=effective_risk_usd,
        leverage_used=leverage_used,
        equity_usd=eq,
        rejection_reason=None,
    )


def candidate_targets(
    data_4h: dict,
    data_15m: dict,
    current_price: float,
    liq_15m: dict | None = None,
    liq_4h: dict | None = None,
) -> dict[str, list[dict]]:
    """Compute structured upside ('long') and downside ('short') target candidates in Python."""
    if current_price <= 0:
        return {"long": [], "short": []}

    atr_15m = float(data_15m.get("atr_14") or 0.0)
    atr_4h = float(data_4h.get("atr_14") or 0.0)
    support = float(data_15m.get("calculated_support") or current_price)
    resistance = float(data_15m.get("calculated_resistance") or current_price)
    max_reach = float(config.MAX_TARGET_4H_ATR)

    raw_levels: list[tuple[str, float]] = [
        ("15m_swing_high", float(data_15m["calculated_resistance"])),
        ("15m_swing_low", float(data_15m["calculated_support"])),
        ("15m_poc", float(data_15m["poc_price"])),
        ("15m_vah", float(data_15m["vah"])),
        ("15m_val", float(data_15m["val"])),
        ("4h_swing_high", float(data_4h["calculated_resistance"])),
        ("4h_swing_low", float(data_4h["calculated_support"])),
        ("4h_poc", float(data_4h["poc_price"])),
        ("4h_vah", float(data_4h["vah"])),
        ("4h_val", float(data_4h["val"])),
    ]
    for tf_name, liq_map in (("15m", liq_15m), ("4h", liq_4h)):
        if not isinstance(liq_map, dict):
            continue
        # liquidation.py stores each cluster's level under "price" (strategy <= 0.3 looked for
        # "price_center" and so silently dropped every liquidation level).
        for idx, c in enumerate(liq_map.get("closest_short_liquidations_above") or (), start=1):
            level = c.get("price", c.get("price_center"))
            if level is not None:
                raw_levels.append((f"liq_{tf_name}_above_{idx}", float(level)))
        for idx, c in enumerate(liq_map.get("closest_long_liquidations_below") or (), start=1):
            level = c.get("price", c.get("price_center"))
            if level is not None:
                raw_levels.append((f"liq_{tf_name}_below_{idx}", float(level)))

    longs: list[dict] = []
    shorts: list[dict] = []
    for label, price in raw_levels:
        if price <= 0 or price == current_price:
            continue
        dist_pct = abs(price - current_price) / current_price * 100.0
        dist_atr = abs(price - current_price) / atr_4h if atr_4h > 0 else None
        within_reach = True if dist_atr is None else dist_atr <= max_reach

        is_long = price > current_price
        verdict = "GO LONG" if is_long else "GO SHORT"
        threat = support if is_long else resistance
        est_net_rr: float | None = None
        clears = False
        if atr_15m > 0:
            test_order = compute_order(
                verdict,
                current_price,
                atr_15m,
                threat,
                price,
                atr_4h=atr_4h if atr_4h > 0 else None,
            )
            if test_order is not None:
                if test_order.risk_reward_ratio is not None:
                    est_net_rr = round(test_order.risk_reward_ratio, 2)
                elif test_order.gross_risk_reward_ratio is not None and test_order.cost_in_r is not None:
                    est_net_rr = round(test_order.gross_risk_reward_ratio - test_order.cost_in_r, 2)
                clears = bool(test_order.valid)

        entry = {
            "label": label,
            "price": _round_price(price),
            "distance_pct": round(dist_pct, 3),
            "distance_4h_atr": round(dist_atr, 2) if dist_atr is not None else None,
            "within_reach": within_reach,
            "estimated_net_rr": est_net_rr,
            "clears_min_rr": clears,
        }
        if is_long:
            longs.append(entry)
        else:
            shorts.append(entry)

    longs.sort(key=lambda c: c["price"])
    shorts.sort(key=lambda c: c["price"], reverse=True)
    return {"long": longs, "short": shorts}


def valid_candidates(candidates: dict[str, list[dict]], side: str) -> list[dict]:
    """Candidates on `side` ("long"/"short") that are within reach and clear net R:R, closest first."""
    return [c for c in candidates.get(side) or () if c.get("within_reach") and c.get("clears_min_rr")]


def tradeable_sides(candidates: dict[str, list[dict]]) -> dict[str, bool]:
    """Which directions have at least one target the Operator would accept."""
    return {side: bool(valid_candidates(candidates, side)) for side in ("long", "short")}


def select_target(candidates: dict[str, list[dict]], verdict: str) -> dict | None:
    """The Operator's target for `verdict`: the closest valid candidate on that side, or None.

    Since strategy 0.4 the order uses this Python-checked level, not the Volume analyst's free-text magnet.
    """
    if verdict not in ("GO LONG", "GO SHORT"):
        return None
    valid = valid_candidates(candidates, "long" if verdict == "GO LONG" else "short")
    return valid[0] if valid else None


def best_valid_target(
    data_4h: dict,
    data_15m: dict,
    current_price: float,
    verdict: str,
    liq_15m: dict | None = None,
    liq_4h: dict | None = None,
) -> float | None:
    """Closest reachable target in `verdict`'s direction that clears net R:R >= MIN_RR_NET, or None."""
    if verdict not in ("GO LONG", "GO SHORT"):
        return None
    cands = candidate_targets(data_4h, data_15m, current_price, liq_15m=liq_15m, liq_4h=liq_4h)
    chosen = select_target(cands, verdict)
    return float(chosen["price"]) if chosen else None


def build_operator_report(entry_price: float, order: OrderCalc) -> dict:
    """The rounded ticket shown on screen, saved in the footprint, and copied into the ledger."""
    report = {
        "order_type": "MARKET",
        "entry_price": _round_price(entry_price),
        "stop_loss": _round_price(order.stop_loss),
        "take_profit": _round_price(order.take_profit),
        "risk_reward_ratio": round(order.risk_reward_ratio, 2) if order.risk_reward_ratio is not None else None,
        "position_size_usd": round(order.position_size_usd, 2) if order.position_size_usd is not None else None,
    }
    if order.gross_risk_reward_ratio is not None:
        report["gross_risk_reward_ratio"] = round(order.gross_risk_reward_ratio, 2)
    if order.cost_in_r is not None:
        report["cost_in_r"] = round(order.cost_in_r, 3)
    if order.risk_usd is not None:
        report["risk_usd"] = round(order.risk_usd, 2)
    if order.leverage_used is not None:
        report["leverage_used"] = round(order.leverage_used, 2)
    if order.equity_usd is not None:
        report["equity_usd"] = round(order.equity_usd, 2)
    return report
