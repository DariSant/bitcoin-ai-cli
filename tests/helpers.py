"""Shared offline test helpers and canned Gemini replies."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from btc_cli import data


def files_under(root: Path) -> list[str]:
    """Sorted relative POSIX paths of every file under `root`."""
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def tech_report(bias: str = "BULLISH") -> dict[str, str]:
    direction = {"BULLISH": "BULLISH", "BEARISH": "BEARISH"}.get(bias, "RANGE")
    return {
        "general_analysis": f"4H and 15m EMA stacks CONFIRMED {direction}. RSI_13 below RSI_47 on both timeframes.",
        "trend_state": f"MACRO: {direction} | MICRO: {direction} | STATUS: ALIGNMENT",
        "momentum_divergence": "RSI_FAST: 52.13 | RSI_SLOW: 60.94 | DELTA: -8.81 | STATE: DECAY",
        "key_level_interaction": "THREAT: SUPPORT | DISTANCE: 0.26% | ACTION: TESTING",
        "bias": bias,
    }


def vol_report(bias: str = "BULLISH", magnet_target: str = "TARGET: 68500.00 | DISTANCE: 2.2%") -> dict[str, str]:
    return {
        "general_analysis": "Volume EXPANSION above VMA_20 with price INSIDE_VALUE on both timeframes.",
        "liquidity_state": "STATUS: INSIDE_VALUE | ACTION: RANGE_ROTATION",
        "volume_momentum": "VOL_VS_VMA: 1.12 | STATE: EXPANSION",
        "magnet_target": magnet_target,
        "bias": bias,
    }


def liq_report(bias: str = "BULLISH") -> dict[str, str]:
    return {
        "general_analysis": "Short pool sits above price; longs remain balanced.",
        "nearest_15m_nodes": "ABOVE: $68,500 (+2.3%) | BELOW: $66,100 (-1.3%) | IMBALANCE: UPSIDE_POOL",
        "nearest_4h_nodes": "ABOVE: $70,000 (+4.5%) | BELOW: $64,500 (-3.7%) | IMBALANCE: UPSIDE_POOL",
        "crowding_and_squeeze": "CROWDING: CROWDED_SHORTS | FUNDING: +0.0010% | RISK: SQUEEZE_RISK",
        "bias": bias,
    }


def manager_report(verdict: str, strategy: str) -> dict[str, str]:
    return {
        "executive_summary": f"{strategy.capitalize()} desk verdict {verdict} on the canned test reports.",
        "confluence_matrix": "STRUCTURE: ALIGN | VOLUME: SUPPORTIVE | LIQUIDATIONS: CONFIRMING",
        "risk_vector": "THREAT_PROXIMITY: LOW | MAGNET_PULL: STRONG | OVERALL_RISK: ASYMMETRIC",
        "final_verdict": verdict,
    }


def cycle_replies(
    def_verdict: str | None = "GO LONG",
    greed_verdict: str | None = "SIT ON HANDS",
    bias: str = "BULLISH",
    magnet: str = "TARGET: 68500.00 | DISTANCE: 2.2%",
) -> list[str]:
    """Canned JSON strings for one full v2 run_cycle (3 subagents + requested orchestrators)."""
    replies = [
        json.dumps(tech_report(bias)),
        json.dumps(vol_report(bias, magnet)),
        json.dumps(liq_report(bias)),
    ]
    if def_verdict is not None:
        replies.append(json.dumps(manager_report(def_verdict, "defensive")))
    if greed_verdict is not None:
        replies.append(json.dumps(manager_report(greed_verdict, "greedy")))
    return replies


def stub_liquidation_feed(monkeypatch, exchange) -> None:
    """Monkeypatch `data.fetch_liquidation_inputs` with offline fixture series."""

    def fake_inputs(symbol: str = "BTC/USDT:USDT", timeframe: str = "15m", limit=None, client=None, now_ms=None):
        rows = exchange.candles[timeframe]
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = data.filter_closed_candles(df, timeframe, now_ms=now_ms)
        ts = df["timestamp"].tolist()
        oi = pd.DataFrame([{"timestamp": t, "sumOpenInterestValue": 1_000_000_000.0 + idx * 1_000_000.0} for idx, t in enumerate(ts)])
        ls = pd.DataFrame([{"timestamp": t, "longShortRatio": 1.2} for t in ts])
        tk = pd.DataFrame([{"timestamp": t, "buySellRatio": 1.1} for t in ts])
        return {"ohlcv": df, "oi": oi, "top_ls": ls, "taker": tk, "funding_rate": 0.0001}

    monkeypatch.setattr(data, "fetch_liquidation_inputs", fake_inputs)
