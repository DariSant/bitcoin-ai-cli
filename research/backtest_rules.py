"""Layer 1 walk-forward mechanical null & stress backtest on synthetic datasets (0 Gemini calls)."""

import argparse
from bisect import bisect_right
from collections import Counter
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from btc_cli import config, ledger, trade_operator
from btc_cli.indicators import calculate_indicators, compute_rvol, evaluate_activity_gate
from synthetic_data.builders import load_dataset, resample_ohlcv
from synthetic_data.generate import regime_at_bar

STRATEGIES = ("always_long", "always_short", "ema_cross", "seeded_random")
TF_15M_MS = 900_000
TF_4H_MS = 14_400_000


def _slice_closed(df_full: pd.DataFrame, end_ts_list: list[int], t_ms: int, limit: int) -> pd.DataFrame:
    end_idx = bisect_right(end_ts_list, t_ms)
    start_idx = max(0, end_idx - limit)
    return df_full.iloc[start_idx:end_idx]


def _pick_target(data_4h: dict, data_15m: dict, price: float, verdict: str) -> float:
    cands = trade_operator.candidate_targets(data_4h, data_15m, price)
    direction = "long" if verdict == "GO LONG" else "short"
    stop_floor = max(config.MIN_STOP_ATR * float(data_15m["atr_14"]), config.MIN_STOP_4H_ATR * float(data_4h["atr_14"]))
    min_tp_dist = stop_floor * (config.MIN_RR_NET + 0.35)
    for c in cands[direction]:
        c_price = float(c["price"])
        if c["within_reach"] and abs(c_price - price) >= min_tp_dist:
            return c_price
    atr4 = float(data_4h["atr_14"])
    step = max(min_tp_dist, min(2.2 * atr4, price * 0.04)) if atr4 > 0 else price * 0.02
    return price + step if verdict == "GO LONG" else max(0.01, price - step)


def run_mechanical_backtest(
    dataset: dict[str, Any],
    *,
    strategies: tuple[str, ...] = STRATEGIES,
    cadence_minutes: int = 30,
    seed: int = 42,
    starting_balance: float | None = None,
    start_after_ms: int | None = None,
) -> dict[str, Any]:
    """Walk forward strictly chronologically (zero look-ahead, zero AI calls) over 1m candles."""
    candles_1m = sorted(dataset["candles_1m"], key=lambda r: int(r[0]))
    if len(candles_1m) < 10_000:
        raise ValueError(f"Dataset too short ({len(candles_1m)} 1m bars) for 4H EMA_144 warm-up.")

    bars_15m = resample_ohlcv(candles_1m, "15m")
    bars_4h = resample_ohlcv(candles_1m, "4h")

    cols = ["timestamp", "open", "high", "low", "close", "volume"]
    df_15m_all = pd.DataFrame(bars_15m, columns=cols)
    df_4h_all = pd.DataFrame(bars_4h, columns=cols)
    end_15m = [int(r[0]) + TF_15M_MS for r in bars_15m]
    end_4h = [int(r[0]) + TF_4H_MS for r in bars_4h]
    ts_1m = [int(r[0]) for r in candles_1m]

    ticks_by_minute: dict[int, list[dict[str, Any]]] = {}
    for t in dataset.get("trades") or ():
        m_open = (int(t["timestamp"]) // 60_000) * 60_000
        ticks_by_minute.setdefault(m_open, []).append(t)

    funding_all = sorted(dataset.get("funding") or [], key=lambda f: int(f["timestamp"]))
    funding_ts = [int(f["timestamp"]) for f in funding_all]

    regime_spans = dataset.get("meta", {}).get("regime_spans") or []

    # Warm-up ends after 160 closed 4h bars so EMA_144 + RSI_47 + ATR_14 are always non-NaN
    warmup_idx = min(len(bars_4h) - 1, 160)
    start_ms = end_4h[warmup_idx - 1]
    end_ms = ts_1m[-1] - (config.MAX_HOLD_HOURS + 1) * 3_600_000
    if end_ms <= start_ms:
        end_ms = ts_1m[-1] - 4 * 3_600_000

    step_ms = cadence_minutes * 60_000
    base_eq = float(config.ACCOUNT_BALANCE_USDT if starting_balance is None else starting_balance)
    rng = np.random.default_rng(seed)
    effective_start_ms = max(start_ms, int(start_after_ms)) if start_after_ms is not None else start_ms

    state: dict[str, dict[str, Any]] = {}
    for s in strategies:
        state[s] = {
            "open_until_ms": 0,
            "equity": base_eq,
            "peak_equity": base_eq,
            "max_dd_pct": 0.0,
            "trades": [],
            "gate_skips": 0,
            "gate_skip_reasons": Counter(),
            "operator_rejections": 0,
            "rejection_reasons": Counter(),
            "equity_curve": [[effective_start_ms, round(base_eq, 2)]],
        }

    total_slots = 0
    gate_passed_slots = 0

    for t_ms in range(start_ms, end_ms, step_ms):
        if start_after_ms is not None and t_ms < start_after_ms:
            continue
        total_slots += 1
        s4h = _slice_closed(df_4h_all, end_4h, t_ms, config.ANALYSIS_CANDLES)
        s15m = _slice_closed(df_15m_all, end_15m, t_ms, config.ANALYSIS_CANDLES)
        if len(s4h) < 150 or len(s15m) < 150:
            continue

        d4h = calculate_indicators(s4h, "4h")
        d15m = calculate_indicators(s15m, "15m")
        rvol = compute_rvol(s15m)
        gate = evaluate_activity_gate(d4h, d15m, rvol)
        price = float(d15m["price"])

        bar_idx = max(0, bisect_right(ts_1m, t_ms) - 1)
        regime = regime_at_bar(regime_spans, bar_idx) if regime_spans else "unknown"

        if not gate.passed:
            for s in strategies:
                st = state[s]
                if t_ms < st["open_until_ms"]:
                    continue
                st["gate_skips"] += 1
                for r in gate.reasons:
                    st["gate_skip_reasons"][r] += 1
            continue

        gate_passed_slots += 1
        random_verdict = "GO LONG" if rng.random() < 0.5 else "GO SHORT"

        # Forward 1m slice built once per passing timestamp if any strategy opens a trade
        fwd_start_ms = (t_ms // 60_000) * 60_000
        fwd_i0 = bisect_right(ts_1m, fwd_start_ms - 1)
        fwd_i1 = min(len(candles_1m), fwd_i0 + (config.MAX_HOLD_HOURS + 2) * 60)
        fwd_1m = candles_1m[fwd_i0:fwd_i1]
        fwd_end_ms = fwd_1m[-1][0] + 60_000 if fwd_1m else t_ms + 60_000
        f_lo = bisect_right(funding_ts, t_ms)
        f_hi = bisect_right(funding_ts, fwd_end_ms)
        fwd_funding = funding_all[f_lo:f_hi]

        for s in strategies:
            st = state[s]
            if t_ms < st["open_until_ms"]:
                continue

            if s == "always_long":
                verdict = "GO LONG"
            elif s == "always_short":
                verdict = "GO SHORT"
            elif s == "ema_cross":
                verdict = "GO LONG" if d15m["ema_34"] > d15m["ema_89"] else "GO SHORT"
            else:
                verdict = random_verdict

            threat = d15m["calculated_support"] if verdict == "GO LONG" else d15m["calculated_resistance"]
            target = _pick_target(d4h, d15m, price, verdict)
            order = trade_operator.compute_order(
                verdict, price, d15m["atr_14"], threat, target,
                atr_4h=d4h["atr_14"], equity_usd=st["equity"],
            )
            if order is None or not order.valid:
                st["operator_rejections"] += 1
                if order and order.rejection_reason:
                    st["rejection_reasons"][order.rejection_reason] += 1
                continue

            trade = {
                "symbol": dataset.get("meta", {}).get("symbol", "BTC/USDT:USDT"),
                "status": "OPEN",
                "entry_timestamp": t_ms / 1000.0,
                "verdict": verdict,
                "entry_price": price,
                "stop_loss": order.stop_loss,
                "take_profit": order.take_profit,
                "position_size_usd": order.position_size_usd,
                "risk_usd": order.risk_usd,
                "cost_in_r": order.cost_in_r,
            }
            res = ledger.resolve_trade(
                trade,
                fwd_1m,
                ticks_by_minute=ticks_by_minute,
                funding_rates=fwd_funding,
                now_ms=fwd_end_ms,
            )
            if res is None:
                continue

            close_ms = int(res.close_timestamp * 1000)
            st["open_until_ms"] = max(t_ms + step_ms, close_ms)
            st["equity"] = max(0.0, st["equity"] + res.pnl_net)
            st["peak_equity"] = max(st["peak_equity"], st["equity"])
            if st["peak_equity"] > 0:
                dd = (st["peak_equity"] - st["equity"]) / st["peak_equity"] * 100.0
                st["max_dd_pct"] = max(st["max_dd_pct"], dd)
            st["equity_curve"].append([close_ms, round(st["equity"], 2)])
            st["trades"].append({
                "entry_ms": t_ms,
                "close_ms": close_ms,
                "regime": regime,
                "verdict": verdict,
                "result": res.result,
                "resolution_method": res.resolution_method,
                "cost_in_r": round(order.cost_in_r or 0.0, 4),
                "pnl_gross": res.pnl_gross,
                "fees": res.fees,
                "slippage": res.slippage,
                "funding": res.funding,
                "pnl_net": res.pnl_net,
                "r_multiple": res.r_multiple,
                "mae_pct": res.mae_pct,
                "mfe_pct": res.mfe_pct,
            })

    summary: dict[str, Any] = {}
    for s in strategies:
        st = state[s]
        trades = st["trades"]
        n = len(trades)
        wins = sum(1 for t in trades if t["result"] == "WIN")
        losses = sum(1 for t in trades if t["result"] == "LOSS")
        time_exits = sum(1 for t in trades if t["result"] == "TIME_EXIT")
        unresolved = sum(1 for t in trades if t["result"].startswith("UNRESOLVED"))
        r_vals = [float(t["r_multiple"]) for t in trades]
        avg_r = float(np.mean(r_vals)) if r_vals else 0.0
        se_r = float(np.std(r_vals, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        avg_cost_r = float(np.mean([float(t["cost_in_r"]) for t in trades])) if trades else 0.0

        gross_wins = sum(t["pnl_net"] for t in trades if t["pnl_net"] > 0)
        gross_losses = abs(sum(t["pnl_net"] for t in trades if t["pnl_net"] < 0))
        pf = (gross_wins / gross_losses) if gross_losses > 0 else (99.0 if gross_wins > 0 else 0.0)

        decided = wins + losses
        wr = (wins / decided * 100.0) if decided > 0 else 0.0

        # Downsample equity curve to <= 160 points for clean HTML SVG rendering
        eq_curve = st["equity_curve"]
        if len(eq_curve) > 160:
            step = max(1, len(eq_curve) // 150)
            eq_curve = [*eq_curve[::step], eq_curve[-1]]

        # Null check: on edgeless synthetic data, avg_r should sit near -avg_cost_r within 3*SE
        expected_r = -avg_cost_r
        theo_se = 1.6 / math.sqrt(max(n, 1))
        tol = max(3.0 * se_r, 3.0 * theo_se, 0.25)
        if n == 0:
            null_status = "PASS"
        elif n < 10:
            null_status = "LOW_N" if abs(avg_r - expected_r) <= tol else "WARN"
        else:
            null_status = "PASS" if abs(avg_r - expected_r) <= tol else "WARN"

        reg_breakdown: dict[str, dict[str, Any]] = {}
        for t in trades:
            rb = reg_breakdown.setdefault(t["regime"], {"trades": 0, "wins": 0, "r_sum": 0.0})
            rb["trades"] += 1
            if t["result"] == "WIN":
                rb["wins"] += 1
            rb["r_sum"] += t["r_multiple"]
        for reg, rb in reg_breakdown.items():
            rb["avg_r"] = round(rb["r_sum"] / rb["trades"], 3) if rb["trades"] else 0.0

        summary[s] = {
            "trades": n,
            "wins": wins,
            "losses": losses,
            "time_exits": time_exits,
            "unresolved": unresolved,
            "win_rate_pct": round(wr, 2),
            "avg_r": round(avg_r, 4),
            "se_r": round(se_r, 4),
            "total_r": round(sum(r_vals), 3),
            "expected_null_r": round(expected_r, 4),
            "null_test_status": null_status,
            "start_equity": round(base_eq, 2),
            "end_equity": round(st["equity"], 2),
            "total_pnl_net": round(st["equity"] - base_eq, 2),
            "max_drawdown_pct": round(st["max_dd_pct"], 2),
            "profit_factor": round(pf, 2),
            "total_fees": round(sum(t["fees"] for t in trades), 2),
            "total_slippage": round(sum(t["slippage"] for t in trades), 2),
            "total_funding": round(sum(t["funding"] for t in trades), 2),
            "gate_skips": st["gate_skips"],
            "gate_skip_reasons": dict(st["gate_skip_reasons"]),
            "operator_rejections": st["operator_rejections"],
            "rejection_reasons": dict(st["rejection_reasons"]),
            "equity_curve": eq_curve,
            "r_values": [round(r, 3) for r in r_vals[:400]],
            "mae_mfe_pairs": [[t["mae_pct"], t["mfe_pct"], t["result"]] for t in trades[:250]],
            "regime_breakdown": reg_breakdown,
        }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_meta": dataset.get("meta", {}),
        "strategy_version": config.STRATEGY_VERSION,
        "cadence_minutes": cadence_minutes,
        "start_after_ms": start_after_ms,
        "total_slots": total_slots,
        "gate_passed_slots": gate_passed_slots,
        "gate_skip_rate_pct": round(((total_slots - gate_passed_slots) / total_slots * 100.0) if total_slots else 0.0, 2),
        "strategies": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Layer 1 offline walk-forward rule backtest on synthetic data.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--cadence", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--last-days", type=int, default=None, help="Only record trades/skips in the last N days (earlier bars warm up indicators).")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "research" / "results" / "mechanical_backtest.json")
    args = parser.parse_args()

    ds = load_dataset(args.dataset)
    start_after_ms: int | None = None
    if args.last_days is not None:
        if args.last_days <= 0:
            raise ValueError(f"--last-days must be positive, got {args.last_days}")
        end_1m_ms = max(int(r[0]) for r in ds["candles_1m"])
        start_after_ms = end_1m_ms - args.last_days * 86_400_000
    report = run_mechanical_backtest(
        ds,
        cadence_minutes=args.cadence,
        seed=args.seed,
        start_after_ms=start_after_ms,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for strat, m in report["strategies"].items():
        print(
            f"[{m['null_test_status']}] {strat}: {m['trades']} trades | WR {m['win_rate_pct']:.1f}% | "
            f"Avg R {m['avg_r']:+.3f} ± {m['se_r']:.3f} (expected {m['expected_null_r']:+.3f}) | "
            f"Net ${m['total_pnl_net']:+.2f} | MaxDD {m['max_drawdown_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
