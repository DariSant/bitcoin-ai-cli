"""Pure quantitative statistics and editorial HTML report for the paired-arm study.

Pure: takes parsed JSONL rows, returns dicts and self-contained HTML. No disk or network I/O.
"""

from datetime import datetime, timezone
import html
import random
from typing import Any

from btc_cli import config

ARM_ORDER = ("P", "NL", "RAW", "M", "B:trend_4h", "B:ema_cross", "B:random", "B:consensus")
STRATEGY_ORDER = ("defensive", "greedy", "baseline")


def _sort_key(pair: tuple[str, str]) -> tuple[int, str, int, str]:
    arm, strat = pair
    arm_idx = ARM_ORDER.index(arm) if arm in ARM_ORDER else len(ARM_ORDER)
    strat_idx = STRATEGY_ORDER.index(strat) if strat in STRATEGY_ORDER else len(STRATEGY_ORDER)
    return (arm_idx, arm, strat_idx, strat)


def _block_bootstrap_ci(
    diffs_by_day: dict[str, list[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    days = sorted(diffs_by_day)
    if not days:
        return None, None
    if len(days) == 1:
        vals = diffs_by_day[days[0]]
        mean_val = sum(vals) / len(vals)
        return round(mean_val, 4), round(mean_val, 4)

    rng = random.Random(seed)
    n_days = len(days)
    boots: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        count = 0
        for d in rng.choices(days, k=n_days):
            day_vals = diffs_by_day[d]
            total += sum(day_vals)
            count += len(day_vals)
        if count > 0:
            boots.append(total / count)
    if not boots:
        return None, None
    boots.sort()
    lo_idx = max(0, int(0.025 * len(boots)))
    hi_idx = min(len(boots) - 1, int(0.975 * len(boots)))
    return round(boots[lo_idx], 4), round(boots[hi_idx], 4)


def _pair_metrics(
    dec_a: dict[str, dict[str, Any]],
    dec_b: dict[str, dict[str, Any]],
    res_map: dict[str, dict[str, Any]],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    shared_cycles = sorted(set(dec_a) & set(dec_b))
    agree_checked = 0
    agree_count = 0
    diffs_by_day: dict[str, list[float]] = {}
    all_diffs: list[float] = []

    for cid in shared_cycles:
        a = dec_a[cid]
        b = dec_b[cid]
        act_a = a.get("action")
        act_b = b.get("action")
        if act_a == "SKIPPED_ERROR" or act_b == "SKIPPED_ERROR":
            continue

        agree_checked += 1
        if a.get("verdict") == b.get("verdict"):
            agree_count += 1

        ra_row = res_map.get(str(a.get("decision_id")))
        rb_row = res_map.get(str(b.get("decision_id")))

        if act_a == "SHADOW_OPEN" and (ra_row is None or ra_row.get("result") not in ("WIN", "LOSS", "TIME_EXIT")):
            continue
        if act_b == "SHADOW_OPEN" and (rb_row is None or rb_row.get("result") not in ("WIN", "LOSS", "TIME_EXIT")):
            continue
        if act_a != "SHADOW_OPEN" and act_b != "SHADOW_OPEN":
            continue

        r_a = float(ra_row["r_multiple"]) if (act_a == "SHADOW_OPEN" and ra_row is not None) else 0.0
        r_b = float(rb_row["r_multiple"]) if (act_b == "SHADOW_OPEN" and rb_row is not None) else 0.0
        diff = r_a - r_b
        all_diffs.append(diff)
        day = str(a.get("timestamp_utc") or b.get("timestamp_utc") or "")[:10] or "unknown"
        diffs_by_day.setdefault(day, []).append(diff)

    delta_r = round(sum(all_diffs) / len(all_diffs), 4) if all_diffs else None
    ci_low, ci_high = _block_bootstrap_ci(diffs_by_day, n_boot=n_boot, seed=seed) if all_diffs else (None, None)
    agreement_pct = round(agree_count / agree_checked * 100.0, 2) if agree_checked > 0 else None

    return {
        "shared_cycles": agree_checked,
        "agreement_count": agree_count,
        "agreement_pct": agreement_pct,
        "paired_outcome_cycles": len(all_diffs),
        "days": len(diffs_by_day),
        "delta_r": delta_r,
        "ci_low": ci_low,
        "ci_high": ci_high,
    }


def compute_experiment_stats(
    decisions: list[dict[str, Any]],
    resolved: list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-arm summary metrics, paired delta-R CIs, and Q1-Q3 decision status."""
    res_map: dict[str, dict[str, Any]] = {
        str(r["decision_id"]): r for r in resolved if "decision_id" in r
    }

    by_group: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_group_cycle: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    all_cycles: set[str] = set()
    timestamps: list[str] = []

    for d in decisions:
        arm = str(d.get("arm", ""))
        strat = str(d.get("strategy", ""))
        cid = str(d.get("cycle_id", ""))
        if not arm or not cid:
            continue
        all_cycles.add(cid)
        if d.get("timestamp_utc"):
            timestamps.append(str(d["timestamp_utc"]))
        key = (arm, strat)
        by_group.setdefault(key, []).append(d)
        by_group_cycle.setdefault(key, {})[cid] = d

    arms_summary: list[dict[str, Any]] = []
    for key in sorted(by_group, key=_sort_key):
        arm, strat = key
        rows = by_group[key]
        total = len(rows)
        directional = sum(1 for r in rows if r.get("verdict") in ("GO LONG", "GO SHORT"))
        sit_outs = sum(1 for r in rows if r.get("action") == "SIT_ON_HANDS")
        rejected = sum(1 for r in rows if r.get("action") == "REJECTED")
        rr_low = sum(1 for r in rows if r.get("rejection_reason") == "RR_TOO_LOW")
        no_target = sum(1 for r in rows if r.get("rejection_reason") == "NO_VALID_TARGET_FOR_SIDE")
        errors = sum(1 for r in rows if r.get("action") == "SKIPPED_ERROR")
        shadow_open = sum(1 for r in rows if r.get("action") == "SHADOW_OPEN")

        res_rows = [
            res_map[str(r["decision_id"])]
            for r in rows
            if str(r.get("decision_id")) in res_map
            and res_map[str(r["decision_id"])].get("result") in ("WIN", "LOSS", "TIME_EXIT")
        ]
        n_res = len(res_rows)
        wins = sum(1 for r in res_rows if r.get("result") == "WIN")
        mean_r = round(sum(float(r["r_multiple"]) for r in res_rows) / n_res, 4) if n_res else None
        win_rate = round(wins / n_res * 100.0, 2) if n_res else None

        hits_4h = [r.get("dir_hit_4h") for r in res_rows if r.get("dir_hit_4h") is not None]
        hit_4h_pct = round(sum(1 for h in hits_4h if h) / len(hits_4h) * 100.0, 2) if hits_4h else None

        arms_summary.append({
            "arm": arm,
            "strategy": strat,
            "cycles": total,
            "directional": directional,
            "sit_on_hands": sit_outs,
            "sit_out_rate_pct": round(sit_outs / total * 100.0, 2) if total else None,
            "rejected": rejected,
            "rejection_rate_pct": round(rejected / directional * 100.0, 2) if directional else None,
            "rr_too_low": rr_low,
            "no_valid_target": no_target,
            "errors": errors,
            "shadow_open": shadow_open,
            "resolved": n_res,
            "wins": wins,
            "win_rate_pct": win_rate,
            "mean_r": mean_r,
            "hit_4h_pct": hit_4h_pct,
        })

    comparisons: list[dict[str, Any]] = []
    pair_specs: list[tuple[str, str, tuple[str, str], tuple[str, str]]] = []
    for strat in ("defensive", "greedy"):
        pair_specs.extend([
            ("Q1", f"P ({strat}) vs B:trend_4h", ("P", strat), ("B:trend_4h", "baseline")),
            ("Q1", f"P ({strat}) vs B:ema_cross", ("P", strat), ("B:ema_cross", "baseline")),
            ("Q1", f"P ({strat}) vs B:random", ("P", strat), ("B:random", "baseline")),
            ("Q1", f"P ({strat}) vs B:consensus", ("P", strat), ("B:consensus", "baseline")),
            ("Q2", f"P ({strat}) vs NL ({strat})", ("P", strat), ("NL", strat)),
            ("Q2", f"P ({strat}) vs RAW ({strat})", ("P", strat), ("RAW", strat)),
            ("Q3", f"M ({strat}) vs P ({strat})", ("M", strat), ("P", strat)),
        ])

    for q, label, key_a, key_b in pair_specs:
        if key_a not in by_group_cycle or key_b not in by_group_cycle:
            continue
        metrics = _pair_metrics(
            by_group_cycle[key_a],
            by_group_cycle[key_b],
            res_map,
            n_boot=n_boot,
            seed=seed,
        )
        verdict = _pair_rule_verdict(q, label, metrics)
        comparisons.append({
            "question": q,
            "label": label,
            "arm_a": f"{key_a[0]}:{key_a[1]}",
            "arm_b": f"{key_b[0]}:{key_b[1]}",
            "rule_status": verdict,
            **metrics,
        })

    return {
        "total_cycles": len(all_cycles),
        "total_decisions": len(decisions),
        "total_resolved": len(res_map),
        "first_utc": min(timestamps) if timestamps else None,
        "last_utc": max(timestamps) if timestamps else None,
        "arms": arms_summary,
        "comparisons": comparisons,
    }


def _pair_rule_verdict(question: str, label: str, m: dict[str, Any]) -> str:
    n_out = m["paired_outcome_cycles"]
    dr = m["delta_r"]
    ci_lo = m["ci_low"]
    if question == "Q1" and "B:trend_4h" in label:
        if n_out < 20 or dr is None or ci_lo is None:
            return "INSUFFICIENT_DATA"
        return "PASS" if (dr > 0 and ci_lo > -0.05) else "FAIL"
    if question == "Q2":
        if n_out < 20 or dr is None:
            return "INSUFFICIENT_DATA"
        return "LIQ_EDGE" if dr >= 0.05 else "NO_LIQ_EDGE"
    if question == "Q3":
        agree = m["agreement_pct"]
        if agree is not None and m["shared_cycles"] >= 20 and agree >= 85.0 and (dr is None or dr <= 0):
            return "STAY_FLASH_LITE"
        if n_out >= 20 and dr is not None and dr >= 0.10:
            return "PREMIUM_EDGE"
        return "INSUFFICIENT_DATA" if m["shared_cycles"] < 20 else "MONITORING"
    return "INFO"


def _fmt_num(val: float | None, fmt: str = "+.3f", suffix: str = "") -> str:
    if val is None:
        return "&mdash;"
    return f"{val:{fmt}}{suffix}"


def _build_delta_svg(comparisons: list[dict[str, Any]]) -> str:
    plotted = [c for c in comparisons if c.get("delta_r") is not None]
    if not plotted:
        return '<p class="muted">No resolved paired trades yet — interval plot populates once shadow trades close.</p>'

    width = 760
    row_h = 30
    pad_l = 230
    pad_r = 95
    pad_t = 24
    pad_b = 34
    height = pad_t + pad_b + row_h * len(plotted)
    plot_w = width - pad_l - pad_r

    all_vals = [0.0]
    for c in plotted:
        all_vals.append(float(c["delta_r"]))
        if c["ci_low"] is not None:
            all_vals.append(float(c["ci_low"]))
        if c["ci_high"] is not None:
            all_vals.append(float(c["ci_high"]))
    span = max(0.25, max(abs(v) for v in all_vals) * 1.15)
    lo, hi = -span, span

    def x_pos(v: float) -> float:
        return pad_l + ((v - lo) / (hi - lo)) * plot_w

    zero_x = x_pos(0.0)
    lines = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;height:auto;font-family:ui-monospace,monospace;">',
        f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{height - pad_b}" stroke="#5C5A55" stroke-dasharray="4 3" stroke-width="1"/>',
    ]
    for idx, c in enumerate(plotted):
        cy = pad_t + idx * row_h + row_h * 0.5
        dr = float(c["delta_r"])
        ci_lo = float(c["ci_low"]) if c["ci_low"] is not None else dr
        ci_hi = float(c["ci_high"]) if c["ci_high"] is not None else dr
        color = "#0F766E" if dr >= 0 else "#B42318"
        label = html.escape(str(c["label"]))
        lines.append(
            f'<text x="{pad_l - 10}" y="{cy + 4:.1f}" text-anchor="end" font-size="11" fill="#161618">{label}</text>'
        )
        lines.append(
            f'<line x1="{x_pos(ci_lo):.1f}" y1="{cy:.1f}" x2="{x_pos(ci_hi):.1f}" y2="{cy:.1f}" stroke="{color}" stroke-width="2"/>'
        )
        lines.append(
            f'<circle cx="{x_pos(dr):.1f}" cy="{cy:.1f}" r="4" fill="{color}"/>'
        )
        lines.append(
            f'<text x="{width - pad_r + 8}" y="{cy + 4:.1f}" font-size="11" fill="{color}">{dr:+.3f}R</text>'
        )
    lines.append(
        f'<text x="{zero_x:.1f}" y="{height - 10}" text-anchor="middle" font-size="10" fill="#5C5A55">0.00R (paired parity)</text>'
    )
    lines.append("</svg>")
    return "\n".join(lines)


def render_experiment_html(stats: dict[str, Any], experiment_id: str) -> str:
    """Render a self-contained warm-paper editorial HTML report with zero external CDNs."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    arm_rows_html = []
    for a in stats["arms"]:
        mean_r_cls = "pos" if (a["mean_r"] or 0) > 0 else "neg" if (a["mean_r"] or 0) < 0 else ""
        arm_rows_html.append(
            "<tr>"
            f"<td><strong>{html.escape(a['arm'])}</strong></td>"
            f"<td>{html.escape(a['strategy'])}</td>"
            f"<td class='num'>{a['cycles']}</td>"
            f"<td class='num'>{a['directional']}</td>"
            f"<td class='num'>{_fmt_num(a['sit_out_rate_pct'], '.1f', '%')}</td>"
            f"<td class='num'>{_fmt_num(a['rejection_rate_pct'], '.1f', '%')}</td>"
            f"<td class='num'>{a['resolved']}</td>"
            f"<td class='num'>{_fmt_num(a['win_rate_pct'], '.1f', '%')}</td>"
            f"<td class='num {mean_r_cls}'>{_fmt_num(a['mean_r'], '+.3f', 'R')}</td>"
            f"<td class='num'>{_fmt_num(a['hit_4h_pct'], '.1f', '%')}</td>"
            "</tr>"
        )

    comp_rows_html = []
    for c in stats["comparisons"]:
        dr = c["delta_r"]
        dr_cls = "pos" if (dr or 0) > 0 else "neg" if (dr or 0) < 0 else ""
        ci_str = (
            f"[{c['ci_low']:+.3f}R, {c['ci_high']:+.3f}R]"
            if c["ci_low"] is not None and c["ci_high"] is not None
            else "&mdash;"
        )
        status = html.escape(str(c["rule_status"]))
        comp_rows_html.append(
            "<tr>"
            f"<td>{html.escape(c['question'])}</td>"
            f"<td>{html.escape(c['label'])}</td>"
            f"<td class='num'>{c['shared_cycles']}</td>"
            f"<td class='num'>{_fmt_num(c['agreement_pct'], '.1f', '%')}</td>"
            f"<td class='num'>{c['paired_outcome_cycles']} ({c['days']}d)</td>"
            f"<td class='num {dr_cls}'>{_fmt_num(dr, '+.3f', 'R')}</td>"
            f"<td class='num'>{ci_str}</td>"
            f"<td><span class='badge'>{status}</span></td>"
            "</tr>"
        )

    svg_chart = _build_delta_svg(stats["comparisons"])
    window_str = (
        f"{stats['first_utc']} to {stats['last_utc']}"
        if stats.get("first_utc") and stats.get("last_utc")
        else "No cycles recorded yet"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Bitcoin AI CLI — Experiment {html.escape(experiment_id)}</title>
<style>
  :root {{
    --bg: #F7F5F0; --card: #FFFFFF; --inset: #FAF8F4; --border: #E2DDD5;
    --ink: #161618; --muted: #5C5A55; --pos: #0F766E; --neg: #B42318; --ref: #1D4ED8;
  }}
  body {{ background: var(--bg); color: var(--ink); font-family: "Inter", "Segoe UI", system-ui, sans-serif; font-size: 14px; line-height: 1.5; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; }}
  .ribbon {{ background: var(--inset); border: 1px solid var(--border); padding: 10px 14px; font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 18px; margin-bottom: 20px; }}
  h1, h2 {{ font-family: Georgia, "Times New Roman", serif; font-weight: 600; letter-spacing: -0.01em; margin: 0 0 10px; }}
  h1 {{ font-size: 26px; }}
  h2 {{ font-size: 18px; border-bottom: 1px solid var(--border); padding-bottom: 6px; margin-top: 28px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin: 16px 0 24px; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); padding: 12px 14px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kpi .val {{ font-family: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; font-size: 22px; font-weight: 600; margin-top: 4px; }}
  .panel {{ background: var(--card); border: 1px solid var(--border); padding: 16px; margin-bottom: 18px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid var(--border); padding: 7px 10px; text-align: left; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); background: var(--inset); }}
  td.num, th.num {{ text-align: right; font-family: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace; font-variant-numeric: tabular-nums; }}
  .pos {{ color: var(--pos); font-weight: 600; }}
  .neg {{ color: var(--neg); font-weight: 600; }}
  .muted {{ color: var(--muted); font-size: 13px; }}
  .badge {{ display: inline-block; padding: 2px 7px; border: 1px solid var(--border); background: var(--inset); font-family: ui-monospace, monospace; font-size: 11px; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="ribbon">
    <span><strong>PROVENANCE:</strong> LIVE PAPER STUDY (NO REAL ORDERS)</span>
    <span><strong>EXPERIMENT:</strong> {html.escape(experiment_id)}</span>
    <span><strong>STRATEGY:</strong> v{html.escape(config.STRATEGY_VERSION)}</span>
    <span><strong>WINDOW:</strong> {html.escape(window_str)}</span>
    <span><strong>GENERATED:</strong> {generated}</span>
  </div>
  <h1>Paired-Arm Paper Study Checkpoint</h1>
  <div class="grid">
    <div class="kpi"><div class="lbl">Gated Cycles</div><div class="val">{stats['total_cycles']}</div></div>
    <div class="kpi"><div class="lbl">Arm Decisions</div><div class="val">{stats['total_decisions']}</div></div>
    <div class="kpi"><div class="lbl">Resolved Outcomes</div><div class="val">{stats['total_resolved']}</div></div>
  </div>
  <h2>Per-Arm Performance &amp; Failure Profile (Q1, Q4)</h2>
  <div class="panel">
    <table>
      <thead>
        <tr>
          <th>Arm</th><th>Strategy</th><th class="num">Cycles</th><th class="num">Directional</th>
          <th class="num">Sit-Out</th><th class="num">Op Rejected</th><th class="num">Resolved</th>
          <th class="num">Win Rate</th><th class="num">Mean Net R</th><th class="num">4h Hit</th>
        </tr>
      </thead>
      <tbody>{"".join(arm_rows_html) if arm_rows_html else "<tr><td colspan='10' class='muted'>No decisions recorded yet.</td></tr>"}</tbody>
    </table>
  </div>
  <h2>Paired Differences &amp; Day-Bootstrap 95% CIs (Q1, Q2, Q3)</h2>
  <div class="panel">
    {svg_chart}
    <p class="muted">Block bootstrap resamples UTC days with replacement (95% interval). Non-traded cycles contribute 0.0R once any active shadow trade on the paired cycle resolves.</p>
    <table>
      <thead>
        <tr>
          <th>Question</th><th>Comparison</th><th class="num">Shared Cycles</th>
          <th class="num">Verdict Agree</th><th class="num">Paired Outcomes</th>
          <th class="num">Delta R</th><th class="num">95% Day-Block CI</th><th>Rule Status</th>
        </tr>
      </thead>
      <tbody>{"".join(comp_rows_html) if comp_rows_html else "<tr><td colspan='8' class='muted'>No paired comparisons available yet.</td></tr>"}</tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
