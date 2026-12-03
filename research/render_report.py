"""Self-contained editorial HTML viability report generator (follows report-design-taste SKILL.md)."""

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from synthetic_data.builders import load_dataset
from synthetic_data.generate import PARAMS_FILE
from synthetic_data.validate import compare_dataset_to_baseline


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _safe_json_embed(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("</", "<\\/")


def _svg_equity_curves(strategies: dict[str, Any]) -> str:
    w, h = 580, 260
    pad_l, pad_r, pad_t, pad_b = 58, 92, 18, 30
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    palette = {
        "always_long": "#1D4ED8",
        "always_short": "#B42318",
        "ema_cross": "#0F766E",
        "seeded_random": "#5C5A55",
    }
    curves = {k: v.get("equity_curve") or [] for k, v in strategies.items() if v.get("equity_curve")}
    if not curves:
        return '<svg viewBox="0 0 580 260"><text x="20" y="130" fill="#5C5A55">No trades executed.</text></svg>'

    all_ts = [pt[0] for c in curves.values() for pt in c]
    all_eq = [pt[1] for c in curves.values() for pt in c]
    min_ts, max_ts = min(all_ts), max(all_ts)
    min_eq, max_eq = min(all_eq), max(all_eq)
    if max_ts == min_ts:
        max_ts += 1
    if max_eq == min_eq:
        min_eq -= 100
        max_eq += 100
    eq_pad = (max_eq - min_eq) * 0.12
    lo_eq = min_eq - eq_pad
    hi_eq = max_eq + eq_pad

    def sx(ts: float) -> float:
        return pad_l + ((ts - min_ts) / (max_ts - min_ts)) * plot_w

    def sy(eq: float) -> float:
        return pad_t + plot_h - ((eq - lo_eq) / (hi_eq - lo_eq)) * plot_h

    parts: list[str] = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Equity curves">']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + frac * plot_h
        val = hi_eq - frac * (hi_eq - lo_eq)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ECE7DF" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 3:.1f}" text-anchor="end" class="axis-label">${val:,.0f}</text>')

    y_base = sy(10000.0)
    if pad_t <= y_base <= pad_t + plot_h:
        parts.append(f'<line x1="{pad_l}" y1="{y_base:.1f}" x2="{w - pad_r}" y2="{y_base:.1f}" stroke="#9B968E" stroke-width="1" stroke-dasharray="4 4"/>')

    used_label_y: list[float] = []
    for name, pts in curves.items():
        color = palette.get(name, "#161618")
        d = " ".join(
            f"{'M' if i == 0 else 'L'} {sx(pt[0]):.1f} {sy(pt[1]):.1f}"
            for i, pt in enumerate(pts)
        )
        dash = ' stroke-dasharray="5 3"' if name == "seeded_random" else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1.8"{dash}/>')
        end_x = sx(pts[-1][0]) + 6
        end_y = sy(pts[-1][1]) + 3
        for prev_y in used_label_y:
            if abs(end_y - prev_y) < 12:
                end_y = prev_y + 12
        used_label_y.append(end_y)
        parts.append(
            f'<text x="{end_x:.1f}" y="{end_y:.1f}" class="series-label" fill="{color}">'
            f'{_esc(name.replace("_", " "))} (${pts[-1][1]:,.0f})</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _svg_r_histogram(strategies: dict[str, Any]) -> str:
    w, h = 580, 260
    pad_l, pad_r, pad_t, pad_b = 46, 20, 20, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    pool_name = "seeded_random" if "seeded_random" in strategies else next(iter(strategies), "")
    r_vals = strategies.get(pool_name, {}).get("r_values") or []
    if not r_vals:
        return '<svg viewBox="0 0 580 260"><text x="20" y="130" fill="#5C5A55">No R samples recorded.</text></svg>'

    bins = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    counts = [0] * (len(bins) - 1)
    for r in r_vals:
        placed = False
        for i in range(len(bins) - 1):
            if r < bins[i + 1] or i == len(bins) - 2:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1

    max_c = max(max(counts), 1)
    bw = plot_w / len(counts)
    mean_r = sum(r_vals) / len(r_vals)

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="R-multiple histogram">']
    for frac in (0.0, 0.5, 1.0):
        y = pad_t + plot_h * (1.0 - frac)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ECE7DF" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{y + 3:.1f}" text-anchor="end" class="axis-label">{int(round(max_c * frac))}</text>')

    zero_idx = bins.index(0.0)
    zero_x = pad_l + zero_idx * bw
    parts.append(f'<line x1="{zero_x:.1f}" y1="{pad_t}" x2="{zero_x:.1f}" y2="{pad_t + plot_h}" stroke="#161618" stroke-width="1" stroke-dasharray="3 3"/>')

    for i, c in enumerate(counts):
        bx = pad_l + i * bw + 3
        bar_h = (c / max_c) * plot_h
        by = pad_t + plot_h - bar_h
        fill = "#B42318" if bins[i + 1] <= 0 else "#0F766E"
        parts.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(bw - 6, 4):.1f}" height="{bar_h:.1f}" fill="{fill}" opacity="0.82"/>')
        label = f"{bins[i]:.1f}"
        parts.append(f'<text x="{pad_l + i * bw:.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" class="axis-label">{label}</text>')

    parts.append(
        f'<text x="{w - pad_r}" y="{pad_t + 10}" text-anchor="end" class="series-label" fill="#5C5A55">'
        f'{_esc(pool_name)}: mean = {mean_r:+.3f}R (n={len(r_vals)})</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _svg_mae_mfe(strategies: dict[str, Any]) -> str:
    w, h = 580, 260
    pad_l, pad_r, pad_t, pad_b = 50, 20, 18, 34
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    pts = []
    for m in strategies.values():
        pts.extend(m.get("mae_mfe_pairs") or [])
    if not pts:
        return '<svg viewBox="0 0 580 260"><text x="20" y="130" fill="#5C5A55">No excursion points recorded.</text></svg>'

    max_v = max(max((p[0] for p in pts), default=1.0), max((p[1] for p in pts), default=1.0), 1.0) * 1.1
    colors = {"WIN": "#0F766E", "LOSS": "#B42318", "TIME_EXIT": "#B45309"}

    def sx(v: float) -> float:
        return pad_l + (v / max_v) * plot_w

    def sy(v: float) -> float:
        return pad_t + plot_h - (v / max_v) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="MAE vs MFE scatter">']
    for frac in (0.0, 0.5, 1.0):
        v = max_v * frac
        parts.append(f'<line x1="{pad_l}" y1="{sy(v):.1f}" x2="{w - pad_r}" y2="{sy(v):.1f}" stroke="#ECE7DF" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 6}" y="{sy(v) + 3:.1f}" text-anchor="end" class="axis-label">{v:.1f}%</text>')
        parts.append(f'<text x="{sx(v):.1f}" y="{pad_t + plot_h + 15}" text-anchor="middle" class="axis-label">{v:.1f}%</text>')

    parts.append(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(max_v):.1f}" y2="{sy(max_v):.1f}" stroke="#9B968E" stroke-width="1" stroke-dasharray="4 4"/>')
    for mae, mfe, res in pts[:350]:
        col = colors.get(res, "#5C5A55")
        parts.append(f'<circle cx="{sx(mae):.1f}" cy="{sy(mfe):.1f}" r="3.1" fill="{col}" fill-opacity="0.65"/>')

    parts.append(f'<text x="{w - pad_r}" y="{pad_t + 12}" text-anchor="end" class="axis-label">X = MAE % | Y = MFE % | Diagonal = 1:1 excursion</text>')
    parts.append("</svg>")
    return "".join(parts)


def _svg_cost_drag(strategies: dict[str, Any]) -> str:
    w, h = 580, 260
    pad_l, pad_r, pad_t, pad_b = 110, 28, 22, 28
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    names = list(strategies.keys())
    if not names:
        return '<svg viewBox="0 0 580 260"></svg>'

    totals = []
    for n in names:
        m = strategies[n]
        totals.append(abs(m.get("total_fees", 0)) + abs(m.get("total_slippage", 0)) + abs(m.get("total_funding", 0)))
    max_tot = max(max(totals, default=1.0), 1.0)
    row_h = plot_h / len(names)

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Cost decomposition">']
    for idx, n in enumerate(names):
        m = strategies[n]
        fees = float(m.get("total_fees", 0))
        slip = float(m.get("total_slippage", 0))
        fund = abs(float(m.get("total_funding", 0)))
        y = pad_t + idx * row_h + row_h * 0.22
        bh = min(22.0, row_h * 0.56)
        wf = (fees / max_tot) * plot_w
        ws = (slip / max_tot) * plot_w
        wu = (fund / max_tot) * plot_w

        parts.append(f'<text x="{pad_l - 8}" y="{y + bh * 0.68:.1f}" text-anchor="end" class="axis-label">{_esc(n.replace("_", " "))}</text>')
        parts.append(f'<rect x="{pad_l}" y="{y:.1f}" width="{wf:.1f}" height="{bh:.1f}" fill="#1D4ED8"/>')
        parts.append(f'<rect x="{pad_l + wf:.1f}" y="{y:.1f}" width="{ws:.1f}" height="{bh:.1f}" fill="#B45309"/>')
        parts.append(f'<rect x="{pad_l + wf + ws:.1f}" y="{y:.1f}" width="{wu:.1f}" height="{bh:.1f}" fill="#5C5A55"/>')
        parts.append(
            f'<text x="{pad_l + wf + ws + wu + 6:.1f}" y="{y + bh * 0.68:.1f}" class="axis-label">'
            f'${fees + slip + fund:,.0f}</text>'
        )

    parts.append(
        f'<text x="{pad_l}" y="{h - 6}" class="axis-label">'
        'Blue = Taker Fees (0.05%) | Amber = Slippage (2 bps) | Slate = |Funding|</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def render_html_report(
    dataset: dict[str, Any],
    validation: dict[str, Any],
    backtest: dict[str, Any],
    evaluation: dict[str, Any],
) -> str:
    meta = dataset.get("meta", {})
    is_real_oos = meta.get("data_source") == "REAL_HISTORICAL_OOS"
    provenance_text = (
        "REAL HISTORICAL OUT-OF-SAMPLE REPLAY · NEVER MIX WITH LIVE output_alpha/"
        if is_real_oos
        else "SYNTHETIC EVALUATION ONLY · NEVER MIX WITH LIVE output_alpha/"
    )
    report_kicker = (
        "Bitcoin AI CLI · Out-of-Sample Historical Replay Audit"
        if is_real_oos
        else "Bitcoin AI CLI · Offline Quantitative Verification Dossier"
    )
    report_title = (
        "Out-of-Sample Historical Replay Audit Report"
        if is_real_oos
        else "Synthetic Viability &amp; Behavioral Audit Report"
    )
    report_subhead = (
        "Walk-forward and replay audit over public historical BTC/USDT:USDT perpetual data (dates stripped from prompts), "
        "testing Activity Gate, Operator math, 1m+tick+funding resolution, and Gemini model behavior."
        if is_real_oos
        else "Pre-deployment audit of the Activity Gate, Operator risk/cost math, 1m+tick+funding resolution, and "
        "Orchestrator/Subagent schema discipline across synthetic BTC/USDT:USDT perpetual paths."
    )
    mode = evaluation.get("mode", "dry-run").upper()
    is_dry = mode != "LIVE"
    mode_badge = "DRY-RUN PREVIEW (0 LIVE GEMINI CALLS)" if is_dry else f"LIVE GEMINI EVALUATION ({evaluation.get('live_calls_made', 0)} LIVE CALLS)"
    mode_class = "badge-warn" if is_dry else "badge-blue"

    strat_bt = backtest.get("strategies", {})
    null_passes = sum(1 for v in strat_bt.values() if v.get("null_test_status") == "PASS")
    null_total = len(strat_bt)
    rand_m = strat_bt.get("seeded_random") or next(iter(strat_bt.values()), {})
    val_passes = sum(1 for c in validation.get("checks", []) if c["status"] == "PASS")
    val_total = len(validation.get("checks", []))

    l2 = evaluation.get("layer2_summary", {})
    def_l2 = l2.get("defensive", {})
    greed_l2 = l2.get("greedy", {})
    l3 = evaluation.get("layer3_bakeoff", {})
    agree_pct = l3.get("tier0_vs_tier3_agreement_pct", 100.0)

    # Build HTML tables
    val_rows = "\n".join(
        f"<tr><td>{_esc(c['metric'])}</td><td class='num'>{_esc(c['synthetic'])}</td>"
        f"<td class='num muted'>{_esc(c['target'])}</td>"
        f"<td><span class='badge {'badge-pass' if c['status'] == 'PASS' else 'badge-warn'}'>{_esc(c['status'])}</span></td></tr>"
        for c in validation.get("checks", [])
    )

    bt_rows = []
    for s_name, m in strat_bt.items():
        status_cls = "badge-pass" if m["null_test_status"] == "PASS" else "badge-warn"
        pnl_cls = "pos" if m["total_pnl_net"] > 0 else "neg" if m["total_pnl_net"] < 0 else ""
        bt_rows.append(
            f"<tr>"
            f"<td><strong>{_esc(s_name.replace('_', ' '))}</strong></td>"
            f"<td class='num'>{m['trades']}</td>"
            f"<td class='num'>{m['win_rate_pct']:.1f}%</td>"
            f"<td class='num'>{m['avg_r']:+.3f} ± {m['se_r']:.3f}</td>"
            f"<td class='num muted'>{m['expected_null_r']:+.3f}</td>"
            f"<td class='num {pnl_cls}'>${m['total_pnl_net']:+,.2f}</td>"
            f"<td class='num'>{m['max_drawdown_pct']:.2f}%</td>"
            f"<td class='num'>{m['profit_factor']:.2f}</td>"
            f"<td class='num'>{m['operator_rejections']}</td>"
            f"<td><span class='badge {status_cls}'>{_esc(m['null_test_status'])}</span></td>"
            f"</tr>"
        )

    # Layer 2 table rows
    l2_rows = []
    for s_key, s_lbl in (("defensive", "DEFENSIVE"), ("greedy", "GREEDY")):
        m = l2.get(s_key, {})
        rej_str = ", ".join(f"{k}:{v}" for k, v in (m.get("rejections") or {}).items()) or "none"
        l2_rows.append(
            f"<tr>"
            f"<td><strong>{s_lbl}</strong></td>"
            f"<td class='num'>{m.get('snapshots', 0)}</td>"
            f"<td class='num'>{m.get('sit_rate_pct', 0.0):.1f}%</td>"
            f"<td class='num'>{m.get('opened_trades', 0)}</td>"
            f"<td class='num'>{m.get('win_rate_pct', 0.0):.1f}%</td>"
            f"<td class='num'>{m.get('avg_r', 0.0):+.3f}R</td>"
            f"<td class='num'>{m.get('magnet_parse_rate_pct', 100.0):.1f}%</td>"
            f"<td class='mono-sm'>{_esc(rej_str)}</td>"
            f"</tr>"
        )

    # Regime x Verdict rows
    regime_rows = []
    all_regimes = sorted({r for s in l2.values() for r in (s.get("regime_verdicts") or {}).keys()})
    for reg in all_regimes:
        d_v = (def_l2.get("regime_verdicts") or {}).get(reg, {})
        g_v = (greed_l2.get("regime_verdicts") or {}).get(reg, {})
        regime_rows.append(
            f"<tr>"
            f"<td><strong>{_esc(reg)}</strong></td>"
            f"<td class='num'>{d_v.get('GO LONG', 0)}</td>"
            f"<td class='num'>{d_v.get('GO SHORT', 0)}</td>"
            f"<td class='num'>{d_v.get('SIT ON HANDS', 0)}</td>"
            f"<td class='num'>{g_v.get('GO LONG', 0)}</td>"
            f"<td class='num'>{g_v.get('GO SHORT', 0)}</td>"
            f"<td class='num'>{g_v.get('SIT ON HANDS', 0)}</td>"
            f"</tr>"
        )

    # Layer 3 agreement heatmap + tier table
    tier_names = l3.get("tier_names") or []
    matrix = l3.get("agreement_matrix") or {}
    heat_head = "".join(f"<th class='num'>{_esc(m)}</th>" for m in tier_names)
    heat_rows = []
    for m1 in tier_names:
        cells = [f"<td><strong>{_esc(m1)}</strong></td>"]
        for m2 in tier_names:
            val = float((matrix.get(m1) or {}).get(m2, 100.0))
            alpha = max(0.06, min(0.32, (val - 50.0) / 160.0))
            bg = f"rgba(29, 78, 216, {alpha:.2f})"
            cells.append(f"<td class='num' style='background:{bg}'>{val:.1f}%</td>")
        heat_rows.append(f"<tr>{''.join(cells)}</tr>")

    tier_rows = []
    for m_name, info in (l3.get("per_tier") or {}).items():
        tier_rows.append(
            f"<tr><td>{_esc(info['tier'])}</td><td><strong>{_esc(m_name)}</strong></td>"
            f"<td class='num'>{info['decisions']}</td>"
            f"<td class='num'>{info['trade_rate_pct']:.1f}%</td>"
            f"<td class='num'>{info['avg_latency_ms']} ms</td>"
            f"<td class='num'>{info['schema_valid_pct']:.1f}%</td></tr>"
        )

    flips_html = ""
    flips = l3.get("verdict_flips") or []
    if flips:
        flip_cards = "".join(
            f"<div class='flip-card'>"
            f"<div class='flip-head'><strong>{_esc(f['scenario_id'])}</strong> · {_esc(f['strategy'].upper())} · <span class='muted'>{_esc(f['regime'])}</span></div>"
            f"<div class='flip-grid'>"
            f"<div><span class='badge badge-blue'>tier_0: {_esc(f['tier_0_verdict'])}</span><p>{_esc(f['tier_0_summary'])}</p></div>"
            f"<div><span class='badge badge-neutral'>tier_3_wide: {_esc(f['tier_3_verdict'])}</span><p>{_esc(f['tier_3_summary'])}</p></div>"
            f"</div></div>"
            for f in flips[:8]
        )
        flips_html = f"<h3>Tier Divergence Audit (tier_0 vs tier_3_wide)</h3><div class='flip-list'>{flip_cards}</div>"
    else:
        flips_html = "<p class='muted'>tier_0 and tier_3_wide agreed on 100% of Golden panel decisions.</p>"

    embedded_scenarios = _safe_json_embed(evaluation.get("scenarios") or [])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bitcoin AI CLI — Synthetic Viability Report (v{_esc(backtest.get('strategy_version', '0.3'))})</title>
<style>
  :root {{
    --paper: #F7F5F0;
    --surface: #FFFFFF;
    --inset: #FAF8F4;
    --rule: #E2DDD5;
    --ink: #161618;
    --muted: #5C5A55;
    --pos: #0F766E;
    --pos-bg: #ECFDF5;
    --neg: #B42318;
    --neg-bg: #FEF2F2;
    --warn: #B45309;
    --warn-bg: #FFFBEB;
    --blue: #1D4ED8;
    --blue-bg: #EFF6FF;
    --serif: Georgia, "Times New Roman", serif;
    --sans: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    --mono: "JetBrains Mono", "Cascadia Mono", ui-monospace, monospace;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.55;
  }}
  .provenance-bar {{
    background: var(--ink);
    color: #EAE6DF;
    padding: 8px 24px;
    font-family: var(--mono);
    font-size: 12px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 12px;
    border-bottom: 1px solid #2E2D2A;
  }}
  .container {{
    max-width: 1240px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }}
  header.memo-head {{
    border-bottom: 1px solid var(--rule);
    padding-bottom: 20px;
    margin-bottom: 24px;
  }}
  .kicker {{
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
  }}
  h1 {{
    font-family: var(--serif);
    font-size: 30px;
    font-weight: 600;
    margin: 0 0 8px;
    letter-spacing: -0.01em;
  }}
  .subhead {{
    color: var(--muted);
    margin: 0;
    max-width: 78ch;
  }}
  .badges-row {{
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}
  .badge {{
    display: inline-block;
    padding: 2px 8px;
    font-family: var(--mono);
    font-size: 11px;
    border: 1px solid var(--rule);
    background: var(--inset);
    color: var(--ink);
    border-radius: 3px;
  }}
  .badge-pass {{ background: var(--pos-bg); color: var(--pos); border-color: #A7F3D0; }}
  .badge-neg {{ background: var(--neg-bg); color: var(--neg); border-color: #FECACA; }}
  .badge-warn {{ background: var(--warn-bg); color: var(--warn); border-color: #FDE68A; }}
  .badge-blue {{ background: var(--blue-bg); color: var(--blue); border-color: #BFDBFE; }}
  .badge-neutral {{ background: var(--inset); color: var(--muted); }}

  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 1px;
    background: var(--rule);
    border: 1px solid var(--rule);
    margin-bottom: 32px;
  }}
  .kpi-cell {{
    background: var(--surface);
    padding: 14px 16px;
  }}
  .kpi-label {{
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }}
  .kpi-value {{
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    margin: 4px 0;
  }}
  .kpi-note {{ font-size: 12px; color: var(--muted); }}

  section {{ margin-bottom: 36px; }}
  h2 {{
    font-family: var(--serif);
    font-size: 20px;
    font-weight: 600;
    margin: 0 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--rule);
  }}
  h3 {{
    font-family: var(--sans);
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin: 20px 0 10px;
  }}
  .panel {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 16px;
  }}
  .chart-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 16px;
    margin-top: 16px;
  }}
  .chart-card {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 14px 16px;
  }}
  .chart-title {{ font-weight: 600; font-size: 13px; margin-bottom: 4px; }}
  .chart-cap {{ font-size: 12px; color: var(--muted); margin-bottom: 10px; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .axis-label {{ font-family: var(--mono); font-size: 10px; fill: var(--muted); }}
  .series-label {{ font-family: var(--mono); font-size: 10px; font-weight: 600; }}

  table {{
    width: 100%;
    border-collapse: collapse;
    background: var(--surface);
    border: 1px solid var(--rule);
    font-size: 13px;
  }}
  th, td {{
    padding: 8px 12px;
    border-bottom: 1px solid var(--rule);
    text-align: left;
    vertical-align: top;
  }}
  th {{
    background: var(--inset);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
  }}
  .num {{
    text-align: right;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  .mono-sm {{ font-family: var(--mono); font-size: 11px; }}
  .muted {{ color: var(--muted); }}
  .pos {{ color: var(--pos); }}
  .neg {{ color: var(--neg); }}

  .two-col {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 16px;
  }}
  .flip-list {{ display: grid; gap: 10px; }}
  .flip-card {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 12px 14px;
  }}
  .flip-head {{ margin-bottom: 8px; font-size: 13px; }}
  .flip-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }}
  .flip-grid p {{ margin: 6px 0 0; font-size: 12px; color: var(--muted); }}

  .filters {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 12px;
  }}
  .filters select, .filters input {{
    font-family: var(--sans);
    font-size: 13px;
    padding: 5px 8px;
    border: 1px solid var(--rule);
    background: var(--inset);
    color: var(--ink);
  }}
  tr.inspect-row {{ cursor: pointer; }}
  tr.inspect-row:hover {{ background: var(--inset); }}
  tr.drawer-row {{ background: var(--inset); }}
  .drawer-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    padding: 8px 4px;
  }}
  .drawer-box {{
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 10px 12px;
    font-size: 12px;
  }}
  .drawer-box h4 {{
    margin: 0 0 6px;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }}
  @media (max-width: 720px) {{
    .chart-grid, .two-col, .flip-grid {{ grid-template-columns: 1fr; }}
  }}
</style>
</head>
<body>
<div class="provenance-bar">
  <span>{provenance_text}</span>
  <span>GEN={_esc(meta.get('generator', 'calibrated'))} | SEED={_esc(meta.get('seed', '-'))} | BARS={_esc(meta.get('n_bars', '-'))} (1m) | STRATEGY=v{_esc(backtest.get('strategy_version', '0.3'))}</span>
</div>

<div class="container">
  <header class="memo-head">
    <div class="kicker">{report_kicker}</div>
    <h1>{report_title}</h1>
    <p class="subhead">
      {report_subhead} Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.
    </p>
    <div class="badges-row">
      <span class="badge {mode_class}">{_esc(mode_badge)}</span>
      <span class="badge">Window: {_esc(meta.get('start_utc', '-'))} .. {_esc(meta.get('end_utc', '-'))}</span>
      <span class="badge">Schema Compliance: {evaluation.get('schema_compliance_pct', 100.0):.1f}%</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi-cell">
      <div class="kpi-label">Null Expectancy Check</div>
      <div class="kpi-value">{null_passes}/{null_total} PASS</div>
      <div class="kpi-note">Random avg R: {rand_m.get('avg_r', 0.0):+.3f} vs {rand_m.get('expected_null_r', 0.0):+.3f} cost drag</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Dataset Realism</div>
      <div class="kpi-value">{val_passes}/{val_total} PASS</div>
      <div class="kpi-note">Tails, GARCH clustering &amp; UTC volume</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Activity Gate Filter</div>
      <div class="kpi-value">{backtest.get('gate_skip_rate_pct', 0.0):.1f}%</div>
      <div class="kpi-note">{backtest.get('gate_passed_slots', 0)}/{backtest.get('total_slots', 0)} slots active</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Defensive Selectivity</div>
      <div class="kpi-value">{def_l2.get('sit_rate_pct', 0.0):.1f}% SIT</div>
      <div class="kpi-note">{def_l2.get('opened_trades', 0)} opened / {def_l2.get('snapshots', 0)} states</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Greedy Selectivity</div>
      <div class="kpi-value">{greed_l2.get('sit_rate_pct', 0.0):.1f}% SIT</div>
      <div class="kpi-note">{greed_l2.get('opened_trades', 0)} opened / {greed_l2.get('snapshots', 0)} states</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Golden Tier Agreement</div>
      <div class="kpi-value">{agree_pct:.1f}%</div>
      <div class="kpi-note">tier_0 vs tier_3_wide ({l3.get('golden_snapshots', 0)} states)</div>
    </div>
  </div>

  <section>
    <h2>1. Dataset Realism Verification (Synthetic vs. BTC USDT-M Baseline)</h2>
    <table>
      <thead>
        <tr><th>Empirical Property</th><th class="num">Measured Synthetic</th><th class="num">Baseline Target</th><th>Check</th></tr>
      </thead>
      <tbody>{val_rows}</tbody>
    </table>
  </section>

  <section>
    <h2>2. Layer 1 Mechanical Walk-Forward Backtest (0 Gemini Calls)</h2>
    <p class="muted">Zero-look-ahead 30m walk-forward running real Indicators, Activity Gate, Operator, and 1m+tick+funding Resolution on edgeless data. Passing requires average R to match negative cost drag within 3 SE.</p>
    <table>
      <thead>
        <tr>
          <th>Stand-In Rule</th><th class="num">Trades</th><th class="num">Win Rate</th>
          <th class="num">Avg R ± SE</th><th class="num">Null Target</th><th class="num">Net PnL</th>
          <th class="num">Max DD</th><th class="num">PF</th><th class="num">Op. Rej.</th><th>Null Test</th>
        </tr>
      </thead>
      <tbody>{"".join(bt_rows)}</tbody>
    </table>

    <div class="chart-grid">
      <div class="chart-card">
        <div class="chart-title">Compounding Virtual Equity ($10,000 Start, 3x Leverage Cap)</div>
        <div class="chart-cap">Edgeless mechanical rules drift gently downward solely by taker fees, slippage, and funding.</div>
        {_svg_equity_curves(strat_bt)}
      </div>
      <div class="chart-card">
        <div class="chart-title">Net R-Multiple Distribution (Null Baseline)</div>
        <div class="chart-cap">Verifies losses stay bounded near -1R (plus cost drag) and upside winners extend cleanly.</div>
        {_svg_r_histogram(strat_bt)}
      </div>
      <div class="chart-card">
        <div class="chart-title">MAE vs. MFE Trade Excursion Profile</div>
        <div class="chart-cap">Green = WIN, Crimson = LOSS, Amber = 24h TIME_EXIT. Confirms realistic stop-floor spacing.</div>
        {_svg_mae_mfe(strat_bt)}
      </div>
      <div class="chart-card">
        <div class="chart-title">Execution Cost Drag Decomposition</div>
        <div class="chart-cap">Total USD consumed by 0.05% taker fees, 2 bps slippage, and 8h perpetual funding.</div>
        {_svg_cost_drag(strat_bt)}
      </div>
    </div>
  </section>

  <section>
    <h2>3. Layer 2 Orchestrator &amp; Operator Behavioral Diagnostics</h2>
    <div class="two-col">
      <div>
        <h3>Strategy Behavior &amp; Friction</h3>
        <table>
          <thead>
            <tr>
              <th>Strategy</th><th class="num">States</th><th class="num">SIT %</th><th class="num">Opened</th>
              <th class="num">WR %</th><th class="num">Avg R</th><th class="num">Magnet %</th><th>Rejections</th>
            </tr>
          </thead>
          <tbody>{"".join(l2_rows)}</tbody>
        </table>
      </div>
      <div>
        <h3>Regime × Verdict Matrix</h3>
        <table>
          <thead>
            <tr>
              <th>Regime</th><th class="num">Def Long</th><th class="num">Def Short</th><th class="num">Def Sit</th>
              <th class="num">Grd Long</th><th class="num">Grd Short</th><th class="num">Grd Sit</th>
            </tr>
          </thead>
          <tbody>{"".join(regime_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <section>
    <h2>4. Layer 3 Tier Bake-Off (tier_0 vs tier_1 vs tier_2 vs tier_3_wide)</h2>
    <div class="two-col">
      <div>
        <h3>Pairwise Verdict Agreement Heatmap (%)</h3>
        <table>
          <thead><tr><th>Model</th>{heat_head}</tr></thead>
          <tbody>{"".join(heat_rows)}</tbody>
        </table>
      </div>
      <div>
        <h3>Per-Tier Metrics (Golden Subset)</h3>
        <table>
          <thead><tr><th>Tier</th><th>Model</th><th class="num">Decisions</th><th class="num">Trade %</th><th class="num">Latency</th><th class="num">Schema</th></tr></thead>
          <tbody>{"".join(tier_rows)}</tbody>
        </table>
      </div>
    </div>
    {flips_html}
  </section>

  <section>
    <h2>5. Interactive Scenario Inspector</h2>
    <div class="filters">
      <select id="f-strat">
        <option value="defensive">Strategy: DEFENSIVE</option>
        <option value="greedy">Strategy: GREEDY</option>
      </select>
      <select id="f-regime">
        <option value="">All Regimes</option>
        {"".join(f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in all_regimes)}
      </select>
      <select id="f-verdict">
        <option value="">All Verdicts</option>
        <option value="GO LONG">GO LONG</option>
        <option value="GO SHORT">GO SHORT</option>
        <option value="SIT ON HANDS">SIT ON HANDS</option>
      </select>
      <select id="f-action">
        <option value="">All Outcomes</option>
        <option value="OPENED">OPENED</option>
        <option value="REJECTED">REJECTED</option>
        <option value="SIT_ON_HANDS">SIT ON HANDS</option>
      </select>
      <input id="f-search" type="search" placeholder="Filter by ID or analysis text..." style="flex:1; min-width:180px;">
      <span id="f-count" class="badge" style="align-self:center;">0 shown</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Scenario</th><th>Timestamp UTC</th><th>Regime</th><th class="num">Price</th>
          <th class="num">15m ATR%</th><th>Verdict</th><th>Outcome</th><th class="num">Net R</th>
        </tr>
      </thead>
      <tbody id="inspector-body"></tbody>
    </table>
  </section>
</div>

<script id="eval-data" type="application/json">{embedded_scenarios}</script>
<script>
(function() {{
  const scenarios = JSON.parse(document.getElementById("eval-data").textContent || "[]");
  const tbody = document.getElementById("inspector-body");
  const fStrat = document.getElementById("f-strat");
  const fRegime = document.getElementById("f-regime");
  const fVerdict = document.getElementById("f-verdict");
  const fAction = document.getElementById("f-action");
  const fSearch = document.getElementById("f-search");
  const fCount = document.getElementById("f-count");
  let openId = null;

  function esc(s) {{
    return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[c]);
  }}

  function render() {{
    const strat = fStrat.value;
    const reg = fRegime.value;
    const verd = fVerdict.value;
    const act = fAction.value;
    const q = fSearch.value.trim().toLowerCase();

    const filtered = scenarios.filter(s => {{
      const st = s.strategies[strat];
      if (!st) return false;
      if (reg && s.regime !== reg) return false;
      if (verd && st.orchestrator.final_verdict !== verd) return false;
      if (act && st.outcome.action !== act) return false;
      if (q) {{
        const hay = (s.scenario_id + " " + s.regime + " " + st.orchestrator.executive_summary + " " + s.subagents.technical.general_analysis).toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});

    fCount.textContent = filtered.length + " / " + scenarios.length + " shown";
    tbody.innerHTML = "";

    filtered.forEach(s => {{
      const st = s.strategies[strat];
      const o = st.orchestrator;
      const out = st.outcome;
      const vBadge = o.final_verdict === "GO LONG" ? "badge-pass" : o.final_verdict === "GO SHORT" ? "badge-neg" : "badge-neutral";
      const resText = out.result || out.rejection_reason || out.action;
      const rVal = out.action === "OPENED" && out.result ? (out.r_multiple >= 0 ? "+" : "") + Number(out.r_multiple).toFixed(2) + "R" : "-";
      const rCls = out.r_multiple > 0 ? "pos" : out.r_multiple < 0 ? "neg" : "muted";

      const tr = document.createElement("tr");
      tr.className = "inspect-row";
      tr.innerHTML =
        "<td><strong>" + esc(s.scenario_id) + "</strong></td>" +
        "<td class='mono-sm'>" + esc(s.timestamp_utc) + "</td>" +
        "<td>" + esc(s.regime) + "</td>" +
        "<td class='num'>$" + Number(s.price).toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}) + "</td>" +
        "<td class='num'>" + Number(s.atr_15m_pct).toFixed(2) + "%</td>" +
        "<td><span class='badge " + vBadge + "'>" + esc(o.final_verdict) + "</span></td>" +
        "<td class='mono-sm'>" + esc(resText) + "</td>" +
        "<td class='num " + rCls + "'>" + esc(rVal) + "</td>";
      tr.addEventListener("click", () => {{
        openId = openId === s.scenario_id ? null : s.scenario_id;
        render();
      }});
      tbody.appendChild(tr);

      if (openId === s.scenario_id) {{
        const dr = document.createElement("tr");
        dr.className = "drawer-row";
        const sub = s.subagents;
        dr.innerHTML = "<td colspan='8'><div class='drawer-grid'>" +
          "<div class='drawer-box'><h4>Technical Analyst (" + esc(sub.technical.bias) + ")</h4><div>" + esc(sub.technical.general_analysis) + "</div><div class='mono-sm muted' style='margin-top:6px'>" + esc(sub.technical.trend_state) + "</div></div>" +
          "<div class='drawer-box'><h4>Volume &amp; Liquidity (" + esc(sub.volume_liquidity.bias) + ")</h4><div>" + esc(sub.volume_liquidity.general_analysis) + "</div><div class='mono-sm muted' style='margin-top:6px'>" + esc(sub.volume_liquidity.magnet_target) + "</div></div>" +
          "<div class='drawer-box'><h4>Liquidation Observer (" + esc(sub.liquidation_heatmap.bias) + ")</h4><div>" + esc(sub.liquidation_heatmap.general_analysis) + "</div><div class='mono-sm muted' style='margin-top:6px'>" + esc(sub.liquidation_heatmap.nearest_15m_nodes) + "</div></div>" +
          "<div class='drawer-box'><h4>Orchestrator + Operator (" + esc(strat.toUpperCase()) + ")</h4><div>" + esc(o.executive_summary) + "</div><div class='mono-sm' style='margin-top:6px'>Action: " + esc(resText) + (out.net_rr ? " | Net R:R " + out.net_rr + " | SL $" + out.stop_loss + " | TP $" + out.take_profit : "") + "</div></div>" +
          "</div></td>";
        tbody.appendChild(dr);
      }}
    }});
  }}

  [fStrat, fRegime, fVerdict, fAction].forEach(el => el.addEventListener("change", render));
  fSearch.addEventListener("input", render);
  render();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Render editorial HTML synthetic viability report.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--params", type=Path, default=PARAMS_FILE)
    parser.add_argument("--backtest", type=Path, required=True)
    parser.add_argument("--eval", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "research" / "results" / "synthetic_viability_report.html")
    args = parser.parse_args()

    dataset = load_dataset(args.dataset)
    params = json.loads(args.params.read_text(encoding="utf-8"))
    validation = compare_dataset_to_baseline(dataset, params)
    backtest = json.loads(args.backtest.read_text(encoding="utf-8"))
    evaluation = json.loads(args.eval.read_text(encoding="utf-8"))

    doc = render_html_report(dataset, validation, backtest, evaluation)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(doc, encoding="utf-8", newline="\n")
    print(f"Rendered HTML report -> {args.out} ({len(doc):,} bytes)")


if __name__ == "__main__":
    main()
