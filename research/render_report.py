"""Self-contained editorial HTML viability & A/B comparison report generator (follows report-design-taste SKILL.md)."""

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

_SHARED_CSS = """
  :root {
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
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 14px;
    line-height: 1.55;
  }
  .provenance-bar {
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
  }
  .container {
    max-width: 1240px;
    margin: 0 auto;
    padding: 28px 24px 64px;
  }
  header.memo-head {
    border-bottom: 1px solid var(--rule);
    padding-bottom: 20px;
    margin-bottom: 24px;
  }
  .kicker {
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 6px;
  }
  h1 {
    font-family: var(--serif);
    font-size: 30px;
    font-weight: 600;
    margin: 0 0 8px;
    letter-spacing: -0.01em;
  }
  .subhead {
    color: var(--muted);
    margin: 0;
    max-width: 78ch;
  }
  .badges-row {
    margin-top: 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .badge {
    display: inline-block;
    padding: 2px 8px;
    font-family: var(--mono);
    font-size: 11px;
    border: 1px solid var(--rule);
    background: var(--inset);
    color: var(--ink);
    border-radius: 3px;
  }
  .badge-pass { background: var(--pos-bg); color: var(--pos); border-color: #A7F3D0; }
  .badge-neg { background: var(--neg-bg); color: var(--neg); border-color: #FECACA; }
  .badge-warn { background: var(--warn-bg); color: var(--warn); border-color: #FDE68A; }
  .badge-blue { background: var(--blue-bg); color: var(--blue); border-color: #BFDBFE; }
  .badge-neutral { background: var(--inset); color: var(--muted); }

  .banner-warn {
    background: var(--warn-bg);
    color: var(--warn);
    border: 1px solid #FDE68A;
    padding: 10px 14px;
    margin-bottom: 14px;
    font-size: 13px;
  }

  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    gap: 1px;
    background: var(--rule);
    border: 1px solid var(--rule);
    margin-bottom: 32px;
  }
  .kpi-cell {
    background: var(--surface);
    padding: 14px 16px;
  }
  .kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }
  .kpi-value {
    font-family: var(--mono);
    font-size: 22px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    margin: 4px 0;
  }
  .kpi-note { font-size: 12px; color: var(--muted); }

  section { margin-bottom: 36px; }
  h2 {
    font-family: var(--serif);
    font-size: 20px;
    font-weight: 600;
    margin: 0 0 12px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--rule);
  }
  h3 {
    font-family: var(--sans);
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
    margin: 20px 0 10px;
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 16px;
  }
  .chart-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
    gap: 16px;
    margin-top: 16px;
  }
  .chart-card {
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 14px 16px;
  }
  .chart-title { font-weight: 600; font-size: 13px; margin-bottom: 4px; }
  .chart-cap { font-size: 12px; color: var(--muted); margin-bottom: 10px; }
  .chart-svg { width: 100%; height: auto; display: block; }
  .axis-label { font-family: var(--mono); font-size: 10px; fill: var(--muted); }
  .series-label { font-family: var(--mono); font-size: 10px; font-weight: 600; }

  table {
    width: 100%;
    border-collapse: collapse;
    background: var(--surface);
    border: 1px solid var(--rule);
    font-size: 13px;
  }
  th, td {
    padding: 8px 12px;
    border-bottom: 1px solid var(--rule);
    text-align: left;
    vertical-align: top;
  }
  th {
    background: var(--inset);
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
  }
  tr.delta-row { background: var(--inset); font-weight: 500; }
  .num {
    text-align: right;
    font-family: var(--mono);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .mono-sm { font-family: var(--mono); font-size: 11px; }
  .muted { color: var(--muted); }
  .pos { color: var(--pos); }
  .neg { color: var(--neg); }

  .two-col {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 16px;
  }
  .flip-list { display: grid; gap: 10px; }
  .flip-card {
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 12px 14px;
  }
  .flip-head {
    margin-bottom: 8px;
    font-size: 13px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
  }
  .flip-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 12px;
  }
  .flip-grid p { margin: 6px 0 0; font-size: 12px; color: var(--muted); }
  .liq-note {
    margin-top: 10px;
    padding: 8px 10px;
    background: var(--inset);
    border: 1px solid var(--rule);
    font-size: 12px;
    color: var(--ink);
  }

  .filters {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    margin-bottom: 12px;
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 12px;
  }
  .filters select, .filters input[type="search"] {
    font-family: var(--sans);
    font-size: 13px;
    padding: 5px 8px;
    border: 1px solid var(--rule);
    background: var(--inset);
    color: var(--ink);
  }
  .filter-check {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 13px;
    color: var(--ink);
    cursor: pointer;
    user-select: none;
  }
  tr.inspect-row { cursor: pointer; }
  tr.inspect-row:hover { background: var(--inset); }
  tr.drawer-row { background: var(--inset); }
  .drawer-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 12px;
    padding: 8px 4px;
  }
  .drawer-box {
    background: var(--surface);
    border: 1px solid var(--rule);
    padding: 10px 12px;
    font-size: 12px;
  }
  .drawer-box h4 {
    margin: 0 0 6px;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--muted);
  }
  @media (max-width: 720px) {
    .chart-grid, .two-col, .flip-grid { grid-template-columns: 1fr; }
  }
"""


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _safe_json_embed(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False)
    return raw.replace("</", "<\\/")


def _html_shell(title: str, provenance_left: str, provenance_right: str, body_html: str) -> str:
    """Wrap rendered report body with shared editorial paper-and-ink document shell."""
    return (
        f"<!DOCTYPE html>\n"
        f'<html lang="en">\n'
        f"<head>\n"
        f'<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_esc(title)}</title>\n"
        f"<style>{_SHARED_CSS}</style>\n"
        f"</head>\n"
        f"<body>\n"
        f'<div class="provenance-bar">\n'
        f"  <span>{_esc(provenance_left)}</span>\n"
        f"  <span>{_esc(provenance_right)}</span>\n"
        f"</div>\n"
        f"{body_html}\n"
        f"</body>\n"
        f"</html>\n"
    )


def _resolve_liquidation_source(dataset: dict[str, Any], evaluation: dict[str, Any]) -> str | None:
    """Resolve the liquidation data origin from evaluation, scenarios, or dataset metadata."""
    top = evaluation.get("liquidation_source")
    if top:
        return str(top)
    sources = {
        str(s["liquidation_source"])
        for s in (evaluation.get("scenarios") or [])
        if s.get("liquidation_source")
    }
    if len(sources) == 1:
        return next(iter(sources))
    if len(sources) > 1:
        return "MIXED (" + " + ".join(sorted(sources)) + ")"
    meta_src = (dataset.get("meta") or {}).get("liquidation_source")
    return str(meta_src) if meta_src else None


def _liq_source_badge(liq_source: str | None) -> str:
    """Render semantic badge for liquidation feed provenance."""
    if not liq_source:
        return ""
    cls = "badge-pass" if liq_source == "REAL_BINANCE_FAPI" else "badge-neutral"
    return f'<span class="badge {cls}">Liquidation Feed: {_esc(liq_source)}</span>'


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
        return '<svg viewBox="0 0 580 260" class="chart-svg"><text x="20" y="130" fill="#5C5A55">No trades executed.</text></svg>'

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
        return '<svg viewBox="0 0 580 260" class="chart-svg"><text x="20" y="130" fill="#5C5A55">No R samples recorded.</text></svg>'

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
        return '<svg viewBox="0 0 580 260" class="chart-svg"><text x="20" y="130" fill="#5C5A55">No excursion points recorded.</text></svg>'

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
        return '<svg viewBox="0 0 580 260" class="chart-svg"></svg>'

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


def _svg_ab_cum_r(series: list[dict[str, Any]], strategy_label: str, with_color: str) -> str:
    """Render dual cumulative Net-R inline SVG comparing No-Liq (dashed slate) vs With-Liq (solid)."""
    w, h = 580, 260
    pad_l, pad_r, pad_t, pad_b = 56, 118, 18, 32
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    if not series:
        return (
            f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="{_esc(strategy_label)} cumulative Net R">'
            '<text x="20" y="130" fill="#5C5A55">No cumulative R series recorded.</text></svg>'
        )

    no_vals = [float(pt.get("no_liq_cum_r", 0.0) or 0.0) for pt in series]
    with_vals = [float(pt.get("with_liq_cum_r", 0.0) or 0.0) for pt in series]
    min_r = min(min(no_vals), min(with_vals), 0.0)
    max_r = max(max(no_vals), max(with_vals), 0.0)
    if max_r == min_r:
        min_r -= 0.5
        max_r += 0.5
    pad = (max_r - min_r) * 0.14
    lo_r = min_r - pad
    hi_r = max_r + pad
    n = len(series)

    def sx(idx: int) -> float:
        if n <= 1:
            return pad_l + plot_w * 0.5
        return pad_l + (idx / (n - 1)) * plot_w

    def sy(r_val: float) -> float:
        return pad_t + plot_h - ((r_val - lo_r) / (hi_r - lo_r)) * plot_h

    parts = [f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="{_esc(strategy_label)} cumulative Net R">']
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + frac * plot_h
        val = hi_r - frac * (hi_r - lo_r)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#ECE7DF" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 3:.1f}" text-anchor="end" class="axis-label">{val:+.2f}R</text>')

    y_zero = sy(0.0)
    if pad_t <= y_zero <= pad_t + plot_h:
        parts.append(
            f'<line x1="{pad_l}" y1="{y_zero:.1f}" x2="{w - pad_r}" y2="{y_zero:.1f}" '
            f'stroke="#9B968E" stroke-width="1" stroke-dasharray="4 4"/>'
        )

    tick_indices = [0, n - 1] if n > 1 else [0]
    if n >= 5:
        tick_indices = [0, n // 2, n - 1]
    for ti in tick_indices:
        ts_lbl = str(series[ti].get("timestamp_utc") or series[ti].get("scenario_id") or "")[:10]
        anchor = "start" if ti == 0 and n > 1 else ("end" if ti == n - 1 and n > 1 else "middle")
        parts.append(f'<text x="{sx(ti):.1f}" y="{pad_t + plot_h + 16}" text-anchor="{anchor}" class="axis-label">{_esc(ts_lbl)}</text>')

    arms = (
        ("No-Liq", no_vals, "#5C5A55", ' stroke-dasharray="5 3"'),
        ("With-Liq", with_vals, with_color, ""),
    )
    used_y: list[float] = []
    for label, vals, color, dash in arms:
        if n == 1:
            parts.append(f'<circle cx="{sx(0):.1f}" cy="{sy(vals[0]):.1f}" r="3.5" fill="{color}"/>')
        else:
            d = " ".join(f"{'M' if i == 0 else 'L'} {sx(i):.1f} {sy(v):.1f}" for i, v in enumerate(vals))
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.0"{dash}/>')
        end_x = (sx(n - 1) if n > 1 else sx(0)) + 8
        end_y = sy(vals[-1]) + 3
        for prev_y in used_y:
            if abs(end_y - prev_y) < 13:
                end_y = prev_y + 13
        used_y.append(end_y)
        parts.append(
            f'<text x="{end_x:.1f}" y="{end_y:.1f}" class="series-label" fill="{color}">'
            f'{_esc(label)} ({vals[-1]:+.2f}R)</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _has_quota_exhaustion(evaluation: dict[str, Any], l3: dict[str, Any]) -> tuple[int, bool]:
    """Detect pending quota calls or QUOTA_EXHAUSTED cells across Layer 3 and scenario records."""
    pending = int(evaluation.get("pending_quota_calls") or l3.get("pending_quota_calls") or 0)
    exhausted = pending > 0
    for info in (l3.get("per_tier") or {}).values():
        if info.get("status") == "QUOTA_EXHAUSTED" or int(info.get("quota_exhausted") or 0) > 0:
            exhausted = True
    for rec in evaluation.get("scenarios") or []:
        for st in (rec.get("strategies") or {}).values():
            for cell in (st.get("tier_bakeoff") or {}).values():
                if isinstance(cell, dict) and cell.get("status") == "QUOTA_EXHAUSTED":
                    exhausted = True
    return pending, exhausted


def render_html_report(
    dataset: dict[str, Any],
    validation: dict[str, Any],
    backtest: dict[str, Any],
    evaluation: dict[str, Any],
) -> str:
    """Render self-contained editorial HTML audit report for standard Layer 1-3 evaluation."""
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
        else "Synthetic Viability & Behavioral Audit Report"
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
    live_calls = evaluation.get("live_calls_made", 0)
    cache_hits = evaluation.get("cache_hits", 0)
    if is_dry:
        mode_badge = "DRY-RUN PREVIEW (0 LIVE GEMINI CALLS)"
    elif cache_hits:
        mode_badge = f"LIVE GEMINI EVALUATION ({live_calls} LIVE CALLS, {cache_hits} CACHED)"
    else:
        mode_badge = f"LIVE GEMINI EVALUATION ({live_calls} LIVE CALLS)"
    mode_class = "badge-warn" if is_dry else "badge-blue"

    liq_enabled = evaluation.get("liquidation_enabled", True) is not False
    liq_source = _resolve_liquidation_source(dataset, evaluation)
    if not liq_enabled:
        liq_badge_html = '<span class="badge badge-warn">Liquidation Observer: DISABLED (2-Subagent Baseline)</span>'
    else:
        liq_badge_html = _liq_source_badge(liq_source)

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
    agree_raw = l3.get("tier0_vs_tier3_agreement_pct", 100.0)
    agree_display = f"{float(agree_raw):.1f}%" if agree_raw is not None else "Pending"

    pending_quota, has_quota_exhausted = _has_quota_exhaustion(evaluation, l3)
    quota_banner_html = ""
    if has_quota_exhausted:
        count_txt = f"{pending_quota} Golden Bake-Off / evaluation cell(s)" if pending_quota > 0 else "One or more Golden Bake-Off cells"
        quota_banner_html = (
            '<div class="banner-warn">'
            f"<strong>QUOTA_EXHAUSTED (pending reset):</strong> {_esc(count_txt)} hit daily model quota. "
            "Cached responses are preserved on disk; re-run the same evaluation command after midnight PT to resume remaining calls."
            "</div>"
        )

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

    tier_names = l3.get("tier_names") or []
    matrix = l3.get("agreement_matrix") or {}
    heat_head = "".join(f"<th class='num'>{_esc(m)}</th>" for m in tier_names)
    heat_rows = []
    for m1 in tier_names:
        cells = [f"<td><strong>{_esc(m1)}</strong></td>"]
        for m2 in tier_names:
            raw_val = (matrix.get(m1) or {}).get(m2)
            if raw_val is None:
                cells.append("<td class='num muted'>Pending</td>")
            else:
                val = float(raw_val)
                alpha = max(0.06, min(0.32, (val - 50.0) / 160.0))
                bg = f"rgba(29, 78, 216, {alpha:.2f})"
                cells.append(f"<td class='num' style='background:{bg}'>{val:.1f}%</td>")
        heat_rows.append(f"<tr>{''.join(cells)}</tr>")

    tier_rows = []
    for m_name, info in (l3.get("per_tier") or {}).items():
        decisions = int(info.get("decisions") or 0)
        tier_status = info.get("status")
        tier_exhausted = tier_status == "QUOTA_EXHAUSTED" or int(info.get("quota_exhausted") or 0) > 0
        if decisions == 0 and (tier_exhausted or has_quota_exhausted):
            tier_rows.append(
                f"<tr><td>{_esc(info.get('tier', '-'))}</td><td><strong>{_esc(m_name)}</strong></td>"
                f"<td class='num'>0</td>"
                f"<td colspan='3'><span class='badge badge-warn'>QUOTA_EXHAUSTED (pending reset)</span></td></tr>"
            )
            continue

        trade_pct = info.get("trade_rate_pct")
        avg_lat = info.get("avg_latency_ms")
        schema_pct = info.get("schema_valid_pct")
        status_tag = " <span class='badge badge-warn'>QUOTA_EXHAUSTED (pending reset)</span>" if tier_exhausted else ""
        tier_rows.append(
            f"<tr><td>{_esc(info.get('tier', '-'))}</td><td><strong>{_esc(m_name)}</strong>{status_tag}</td>"
            f"<td class='num'>{decisions}</td>"
            f"<td class='num'>{f'{float(trade_pct):.1f}%' if trade_pct is not None else '-'}</td>"
            f"<td class='num'>{f'{int(avg_lat)} ms' if avg_lat is not None else '-'}</td>"
            f"<td class='num'>{f'{float(schema_pct):.1f}%' if schema_pct is not None else '-'}</td></tr>"
        )

    flips = l3.get("verdict_flips") or []
    if flips:
        flip_cards = "".join(
            f"<div class='flip-card'>"
            f"<div class='flip-head'><span><strong>{_esc(f.get('scenario_id', '-'))}</strong> · "
            f"{_esc(str(f.get('strategy', '')).upper())} · <span class='muted'>{_esc(f.get('regime', '-'))}</span></span></div>"
            f"<div class='flip-grid'>"
            f"<div><span class='badge badge-blue'>tier_0: {_esc(f.get('tier_0_verdict') or 'QUOTA_EXHAUSTED (pending reset)')}</span>"
            f"<p>{_esc(f.get('tier_0_summary') or 'Pending quota reset.')}</p></div>"
            f"<div><span class='badge badge-neutral'>tier_3_wide: {_esc(f.get('tier_3_verdict') or 'QUOTA_EXHAUSTED (pending reset)')}</span>"
            f"<p>{_esc(f.get('tier_3_summary') or 'Pending quota reset.')}</p></div>"
            f"</div></div>"
            for f in flips[:8]
        )
        flips_html = f"<h3>Tier Divergence Audit (tier_0 vs tier_3_wide)</h3><div class='flip-list'>{flip_cards}</div>"
    elif has_quota_exhausted:
        flips_html = "<p class='muted'>Tier divergence audit incomplete: some Golden cells are QUOTA_EXHAUSTED (pending reset).</p>"
    else:
        flips_html = "<p class='muted'>tier_0 and tier_3_wide agreed on 100% of Golden panel decisions.</p>"

    embedded_scenarios = _safe_json_embed(evaluation.get("scenarios") or [])
    regime_options = "".join(f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in all_regimes)

    body_html = f"""<div class="container">
  <header class="memo-head">
    <div class="kicker">{_esc(report_kicker)}</div>
    <h1>{_esc(report_title)}</h1>
    <p class="subhead">
      {_esc(report_subhead)} Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}.
    </p>
    <div class="badges-row">
      <span class="badge {mode_class}">{_esc(mode_badge)}</span>
      {liq_badge_html}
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
      <div class="kpi-value">{_esc(agree_display)}</div>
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
    {quota_banner_html}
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
        {regime_options}
      </select>
      <select id="f-verdict">
        <option value="">All Verdicts</option>
        <option value="GO LONG">GO LONG</option>
        <option value="GO SHORT">GO SHORT</option>
        <option value="SIT ON HANDS">SIT ON HANDS</option>
        <option value="SCHEMA_ERROR">SCHEMA ERROR</option>
      </select>
      <select id="f-action">
        <option value="">All Outcomes</option>
        <option value="OPENED">OPENED</option>
        <option value="REJECTED">REJECTED</option>
        <option value="SIT_ON_HANDS">SIT ON HANDS</option>
        <option value="SCHEMA_ERROR">SCHEMA ERROR</option>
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

  function fmtPrice(v) {{
    const n = Number(v);
    return Number.isFinite(n) ? "$" + n.toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}) : "-";
  }}

  function fmtPct(v) {{
    const n = Number(v);
    return Number.isFinite(n) ? n.toFixed(2) + "%" : "-";
  }}

  function renderSubagentBox(title, obj, extraKey, emptyLabel) {{
    if (!obj) {{
      return "<div class='drawer-box'><h4>" + esc(title) + " (" + esc(emptyLabel) + ")</h4><div class='muted'>" + esc(emptyLabel) + "</div></div>";
    }}
    const bias = obj.bias || "UNKNOWN";
    const body = obj.general_analysis || obj.error || "No analysis recorded.";
    const extra = obj[extraKey] || "";
    return "<div class='drawer-box'><h4>" + esc(title) + " (" + esc(bias) + ")</h4><div>" + esc(body) + "</div>" +
      (extra ? "<div class='mono-sm muted' style='margin-top:6px'>" + esc(extra) + "</div>" : "") + "</div>";
  }}

  function renderBakeoffLine(st) {{
    const bake = st && st.tier_bakeoff;
    if (!bake || !Object.keys(bake).length) return "";
    const parts = Object.keys(bake).map(m => {{
      const cell = bake[m] || {{}};
      if (cell.status === "QUOTA_EXHAUSTED" || (!cell.report && cell.status !== "SCHEMA_ERROR")) {{
        return esc(m) + ": QUOTA_EXHAUSTED (pending reset)";
      }}
      if (cell.status === "SCHEMA_ERROR") {{
        return esc(m) + ": SCHEMA_ERROR";
      }}
      return esc(m) + ": " + esc((cell.report && cell.report.final_verdict) || "-");
    }});
    return "<div class='mono-sm muted' style='margin-top:6px'>Bake-off: " + parts.join(" | ") + "</div>";
  }}

  function render() {{
    const strat = fStrat.value;
    const reg = fRegime.value;
    const verd = fVerdict.value;
    const act = fAction.value;
    const q = fSearch.value.trim().toLowerCase();

    const filtered = scenarios.filter(s => {{
      const st = s.strategies && s.strategies[strat];
      if (!st) return false;
      const o = st.orchestrator || {{}};
      const out = st.outcome || {{}};
      const verdict = o.final_verdict || (out.action === "SCHEMA_ERROR" ? "SCHEMA_ERROR" : "SIT ON HANDS");
      const action = out.action || "";
      if (reg && s.regime !== reg) return false;
      if (verd && verdict !== verd) return false;
      if (act && action !== act) return false;
      if (q) {{
        const tech = s.subagents && s.subagents.technical;
        const hay = [
          s.scenario_id, s.regime, o.executive_summary,
          tech && tech.general_analysis, out.rejection_reason, action
        ].filter(Boolean).join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});

    fCount.textContent = filtered.length + " / " + scenarios.length + " shown";
    tbody.innerHTML = "";

    filtered.forEach(s => {{
      const st = s.strategies[strat];
      const o = st.orchestrator || {{}};
      const out = st.outcome || {{}};
      const verdict = o.final_verdict || (out.action === "SCHEMA_ERROR" ? "SCHEMA_ERROR" : "SIT ON HANDS");
      const vBadge = verdict === "GO LONG" ? "badge-pass" : (verdict === "GO SHORT" || verdict === "SCHEMA_ERROR") ? "badge-neg" : "badge-neutral";
      const resText = out.result || out.rejection_reason || out.action || "UNKNOWN";
      const hasR = out.action === "OPENED" && out.result && out.r_multiple != null && Number.isFinite(Number(out.r_multiple));
      const rNum = hasR ? Number(out.r_multiple) : 0;
      const rVal = hasR ? (rNum >= 0 ? "+" : "") + rNum.toFixed(2) + "R" : "-";
      const rCls = hasR ? (rNum > 0 ? "pos" : rNum < 0 ? "neg" : "muted") : "muted";

      const tr = document.createElement("tr");
      tr.className = "inspect-row";
      tr.innerHTML =
        "<td><strong>" + esc(s.scenario_id) + "</strong></td>" +
        "<td class='mono-sm'>" + esc(s.timestamp_utc) + "</td>" +
        "<td>" + esc(s.regime) + "</td>" +
        "<td class='num'>" + fmtPrice(s.price) + "</td>" +
        "<td class='num'>" + fmtPct(s.atr_15m_pct) + "</td>" +
        "<td><span class='badge " + vBadge + "'>" + esc(verdict) + "</span></td>" +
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
        const sub = s.subagents || {{}};
        const summary = o.executive_summary || (out.action === "SCHEMA_ERROR" ? "Orchestrator or subagent reply failed schema validation (SCHEMA_ERROR)." : "No executive summary recorded.");
        const slTp = out.net_rr ? " | Net R:R " + esc(out.net_rr) + " | SL $" + esc(out.stop_loss) + " | TP $" + esc(out.take_profit) : "";
        dr.innerHTML = "<td colspan='8'><div class='drawer-grid'>" +
          renderSubagentBox("Technical Analyst", sub.technical, "trend_state", "SCHEMA_ERROR") +
          renderSubagentBox("Volume & Liquidity", sub.volume_liquidity, "magnet_target", "SCHEMA_ERROR") +
          renderSubagentBox("Liquidation Observer", sub.liquidation_heatmap, "nearest_15m_nodes", "Disabled") +
          "<div class='drawer-box'><h4>Orchestrator + Operator (" + esc(strat.toUpperCase()) + ")</h4><div>" + esc(summary) + "</div>" +
          "<div class='mono-sm' style='margin-top:6px'>Action: " + esc(resText) + slTp + "</div>" +
          renderBakeoffLine(st) + "</div>" +
          "</div></td>";
        tbody.appendChild(dr);
      }}
    }});
  }}

  [fStrat, fRegime, fVerdict, fAction].forEach(el => el.addEventListener("change", render));
  fSearch.addEventListener("input", render);
  render();
}})();
</script>"""

    prov_right = (
        f"GEN={meta.get('generator', 'calibrated')} | SEED={meta.get('seed', '-')} | "
        f"BARS={meta.get('n_bars', '-')} (1m) | STRATEGY=v{backtest.get('strategy_version', '0.3')}"
    )
    title = f"Bitcoin AI CLI — {'Out-of-Sample Replay' if is_real_oos else 'Synthetic Viability'} Report (v{backtest.get('strategy_version', '0.3')})"
    return _html_shell(title, provenance_text, prov_right, body_html)


def _fmt_rejections(rej: dict[str, Any] | None) -> str:
    if not rej:
        return "none"
    return ", ".join(f"{k}:{v}" for k, v in sorted(rej.items()))


def _ab_effect_badge_cls(effect: str) -> str:
    if effect == "HELPED":
        return "badge-pass"
    if effect == "HURT":
        return "badge-neg"
    return "badge-neutral"


def _ab_verdict_badge_cls(verdict: str) -> str:
    if verdict == "GO LONG":
        return "badge-pass"
    if verdict in ("GO SHORT", "SCHEMA_ERROR"):
        return "badge-neg"
    return "badge-neutral"


def render_ab_comparison_html(ab_data: dict[str, Any]) -> str:
    """Render self-contained editorial HTML report comparing No-Liq vs With-Liq over matched 30d states."""
    matched_snapshots = int(ab_data.get("matched_snapshots") or 0)
    win_start = str(ab_data.get("window_start_utc") or "-")
    win_end = str(ab_data.get("window_end_utc") or "-")
    liq_source = str(ab_data.get("liquidation_source") or "UNKNOWN")
    gen_ts = str(ab_data.get("generated_at_utc") or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"))

    strategies = ab_data.get("strategies") or {}
    def_s = strategies.get("defensive") or {}
    greed_s = strategies.get("greedy") or {}

    def_d_tot = float(def_s.get("delta_total_r") or 0.0)
    def_d_avg = float(def_s.get("delta_avg_r") or 0.0)
    def_flips = int(def_s.get("verdict_flips") or 0)
    def_flip_rate = float(def_s.get("flip_rate_pct") or 0.0)

    greed_d_tot = float(greed_s.get("delta_total_r") or 0.0)
    greed_d_avg = float(greed_s.get("delta_avg_r") or 0.0)
    greed_flips = int(greed_s.get("verdict_flips") or 0)
    greed_flip_rate = float(greed_s.get("flip_rate_pct") or 0.0)

    total_flips = def_flips + greed_flips
    total_decisions = matched_snapshots * 2
    combined_flip_rate = (total_flips / total_decisions * 100.0) if total_decisions > 0 else 0.0

    total_helped = int(def_s.get("helped") or 0) + int(greed_s.get("helped") or 0)
    total_hurt = int(def_s.get("hurt") or 0) + int(greed_s.get("hurt") or 0)
    total_neutral = int(def_s.get("neutral") or 0) + int(greed_s.get("neutral") or 0)

    def _delta_cls(val: float) -> str:
        return "pos" if val > 0 else "neg" if val < 0 else ""

    # Section 1: Side-by-Side Performance & Behavior Comparison Table
    comp_rows: list[str] = []
    for s_key, s_lbl in (("defensive", "DEFENSIVE"), ("greedy", "GREEDY")):
        s_obj = strategies.get(s_key) or {}
        no_m = s_obj.get("no_liq") or {}
        with_m = s_obj.get("with_liq") or {}
        for arm_lbl, m in (("No-Liq (2-Subagent)", no_m), ("With-Liq (3-Subagent)", with_m)):
            tot_r = float(m.get("total_r") or 0.0)
            avg_r = float(m.get("avg_r") or 0.0)
            comp_rows.append(
                f"<tr>"
                f"<td><strong>{s_lbl}</strong></td>"
                f"<td>{_esc(arm_lbl)}</td>"
                f"<td class='num'>{float(m.get('sit_rate_pct') or 0.0):.1f}%</td>"
                f"<td class='num'>{int(m.get('opened_trades') or 0)}</td>"
                f"<td class='num'>{float(m.get('win_rate_pct') or 0.0):.1f}%</td>"
                f"<td class='num {_delta_cls(avg_r)}'>{avg_r:+.3f}R</td>"
                f"<td class='num {_delta_cls(tot_r)}'>{tot_r:+.3f}R</td>"
                f"<td class='mono-sm'>{_esc(_fmt_rejections(m.get('rejections')))}</td>"
                f"</tr>"
            )
        d_sit = float(with_m.get("sit_rate_pct") or 0.0) - float(no_m.get("sit_rate_pct") or 0.0)
        d_open = int(with_m.get("opened_trades") or 0) - int(no_m.get("opened_trades") or 0)
        d_wr = float(with_m.get("win_rate_pct") or 0.0) - float(no_m.get("win_rate_pct") or 0.0)
        d_avg = float(s_obj.get("delta_avg_r") or 0.0)
        d_tot = float(s_obj.get("delta_total_r") or 0.0)
        flips_n = int(s_obj.get("verdict_flips") or 0)
        flips_pct = float(s_obj.get("flip_rate_pct") or 0.0)
        helped_n = int(s_obj.get("helped") or 0)
        hurt_n = int(s_obj.get("hurt") or 0)
        neutral_n = int(s_obj.get("neutral") or 0)
        comp_rows.append(
            f"<tr class='delta-row'>"
            f"<td>{s_lbl}</td>"
            f"<td>Delta (With - No)</td>"
            f"<td class='num'>{d_sit:+.1f} pp</td>"
            f"<td class='num'>{d_open:+d}</td>"
            f"<td class='num'>{d_wr:+.1f} pp</td>"
            f"<td class='num {_delta_cls(d_avg)}'>{d_avg:+.3f}R</td>"
            f"<td class='num {_delta_cls(d_tot)}'>{d_tot:+.3f}R</td>"
            f"<td class='mono-sm'>Flips: {flips_n} ({flips_pct:.1f}%) · +{helped_n} / -{hurt_n} / ~{neutral_n}</td>"
            f"</tr>"
        )

    # Section 3: Verdict-Flip Attribution Cards & Summary
    flips = ab_data.get("flip_attribution") or []
    if flips:
        flip_cards_html = "".join(
            f"<div class='flip-card'>"
            f"<div class='flip-head'>"
            f"<span><strong>{_esc(f.get('scenario_id', '-'))}</strong> · "
            f"{_esc(str(f.get('strategy', '')).upper())} · "
            f"<span class='muted'>{_esc(f.get('regime', '-'))}</span> · "
            f"<span class='mono-sm muted'>{_esc(f.get('timestamp_utc', '-'))}</span></span>"
            f"<span><span class='badge {_ab_effect_badge_cls(str(f.get('verdict_effect', 'NEUTRAL')))}'>"
            f"{_esc(f.get('verdict_effect', 'NEUTRAL'))}</span> "
            f"<strong class='num {_delta_cls(float(f.get('delta_r') or 0.0))}' style='margin-left:6px'>"
            f"ΔR {float(f.get('delta_r') or 0.0):+.3f}R</strong></span>"
            f"</div>"
            f"<div class='flip-grid'>"
            f"<div><span class='badge {_ab_verdict_badge_cls(str(f.get('no_liq_verdict', '')))}'>"
            f"No-Liq: {_esc(f.get('no_liq_verdict', '-'))}</span> "
            f"<span class='mono-sm muted'>({float(f.get('no_liq_r') or 0.0):+.2f}R)</span>"
            f"<p>{_esc(f.get('no_liq_summary') or '-')}</p></div>"
            f"<div><span class='badge {_ab_verdict_badge_cls(str(f.get('with_liq_verdict', '')))}'>"
            f"With-Liq: {_esc(f.get('with_liq_verdict', '-'))}</span> "
            f"<span class='mono-sm muted'>({float(f.get('with_liq_r') or 0.0):+.2f}R)</span>"
            f"<p>{_esc(f.get('with_liq_summary') or '-')}</p></div>"
            f"</div>"
            f"<div class='liq-note'><strong>Liquidation Observer:</strong> {_esc(f.get('liq_summary') or '-')}</div>"
            f"</div>"
            for f in flips
        )
        flips_section_body = f"<div class='flip-list'>{flip_cards_html}</div>"
    else:
        flips_section_body = "<p class='muted'>No verdict flips observed across matched snapshots (No-Liq and With-Liq agreed 100%).</p>"

    matched_rows = ab_data.get("matched_rows") or []
    all_regimes = sorted({str(r.get("regime")) for r in matched_rows if r.get("regime")})
    regime_options = "".join(f'<option value="{_esc(r)}">{_esc(r)}</option>' for r in all_regimes)
    embedded_ab_rows = _safe_json_embed(matched_rows)

    body_html = f"""<div class="container">
  <header class="memo-head">
    <div class="kicker">Bitcoin AI CLI · Independent 30-Day Liquidation Ablation Audit</div>
    <h1>Liquidation Heatmap Observer A/B Comparison Report</h1>
    <p class="subhead">
      Controlled paired ablation over {matched_snapshots} identical out-of-sample BTC/USDT:USDT decision states
      comparing the 2-subagent baseline (No-Liq) against the 3-subagent pipeline (With-Liq). Generated {_esc(gen_ts)}.
    </p>
    <div class="badges-row">
      {_liq_source_badge(liq_source)}
      <span class="badge">Window: {_esc(win_start)} .. {_esc(win_end)}</span>
      <span class="badge">Matched States: {matched_snapshots}</span>
    </div>
  </header>

  <div class="kpi-grid">
    <div class="kpi-cell">
      <div class="kpi-label">Matched 30d States</div>
      <div class="kpi-value">{matched_snapshots}</div>
      <div class="kpi-note">Identical timestamps paired across arms</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Defensive Δ Total R</div>
      <div class="kpi-value {_delta_cls(def_d_tot)}">{def_d_tot:+.3f}R</div>
      <div class="kpi-note">Δ Avg R: {def_d_avg:+.3f}R | Flips: {def_flips} ({def_flip_rate:.1f}%)</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Greedy Δ Total R</div>
      <div class="kpi-value {_delta_cls(greed_d_tot)}">{greed_d_tot:+.3f}R</div>
      <div class="kpi-note">Δ Avg R: {greed_d_avg:+.3f}R | Flips: {greed_flips} ({greed_flip_rate:.1f}%)</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Combined Verdict Flip Rate</div>
      <div class="kpi-value">{combined_flip_rate:.1f}%</div>
      <div class="kpi-note">{total_flips} flips / {total_decisions} decisions</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Flips Helped / Hurt / Neutral</div>
      <div class="kpi-value">{total_helped} / {total_hurt} / {total_neutral}</div>
      <div class="kpi-note">Net R direction on altered verdicts</div>
    </div>
    <div class="kpi-cell">
      <div class="kpi-label">Liquidation Feed Source</div>
      <div class="kpi-value" style="font-size:15px; line-height:1.4;">{_esc(liq_source)}</div>
      <div class="kpi-note">Historical OI, L/S &amp; taker flow origin</div>
    </div>
  </div>

  <section>
    <h2>1. Side-by-Side Performance &amp; Behavior Comparison</h2>
    <table>
      <thead>
        <tr>
          <th>Strategy</th><th>Arm</th><th class="num">SIT Rate</th><th class="num">Opened</th>
          <th class="num">Win Rate</th><th class="num">Avg R</th><th class="num">Total R</th><th>Rejections / Flips</th>
        </tr>
      </thead>
      <tbody>{"".join(comp_rows)}</tbody>
    </table>
  </section>

  <section>
    <h2>2. Cumulative Net R Trajectories (No-Liq vs. With-Liq)</h2>
    <div class="chart-grid">
      <div class="chart-card">
        <div class="chart-title">Defensive Cumulative Net R</div>
        <div class="chart-cap">Dashed slate = No-Liq (2-Subagent Baseline) | Solid emerald = With-Liq (3-Subagent Pipeline) | Dashed grey = 0.00R baseline.</div>
        {_svg_ab_cum_r(def_s.get("cum_r_series") or [], "Defensive", "#0F766E")}
      </div>
      <div class="chart-card">
        <div class="chart-title">Greedy Cumulative Net R</div>
        <div class="chart-cap">Dashed slate = No-Liq (2-Subagent Baseline) | Solid blue = With-Liq (3-Subagent Pipeline) | Dashed grey = 0.00R baseline.</div>
        {_svg_ab_cum_r(greed_s.get("cum_r_series") or [], "Greedy", "#1D4ED8")}
      </div>
    </div>
  </section>

  <section>
    <h2>3. Verdict-Flip Attribution Summary &amp; Audit</h2>
    <table style="margin-bottom: 14px;">
      <thead>
        <tr>
          <th>Strategy</th><th class="num">Verdict Flips</th><th class="num">Flip Rate</th>
          <th class="num">Helped</th><th class="num">Hurt</th><th class="num">Neutral</th>
          <th class="num">Δ Avg R</th><th class="num">Δ Total R</th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>DEFENSIVE</strong></td>
          <td class="num">{def_flips}</td><td class="num">{def_flip_rate:.1f}%</td>
          <td class="num pos">{int(def_s.get('helped') or 0)}</td>
          <td class="num neg">{int(def_s.get('hurt') or 0)}</td>
          <td class="num">{int(def_s.get('neutral') or 0)}</td>
          <td class="num {_delta_cls(def_d_avg)}">{def_d_avg:+.3f}R</td>
          <td class="num {_delta_cls(def_d_tot)}">{def_d_tot:+.3f}R</td>
        </tr>
        <tr>
          <td><strong>GREEDY</strong></td>
          <td class="num">{greed_flips}</td><td class="num">{greed_flip_rate:.1f}%</td>
          <td class="num pos">{int(greed_s.get('helped') or 0)}</td>
          <td class="num neg">{int(greed_s.get('hurt') or 0)}</td>
          <td class="num">{int(greed_s.get('neutral') or 0)}</td>
          <td class="num {_delta_cls(greed_d_avg)}">{greed_d_avg:+.3f}R</td>
          <td class="num {_delta_cls(greed_d_tot)}">{greed_d_tot:+.3f}R</td>
        </tr>
      </tbody>
    </table>
    {flips_section_body}
  </section>

  <section>
    <h2>4. Interactive Side-by-Side Scenario Inspector</h2>
    <div class="filters">
      <select id="ab-f-strat">
        <option value="defensive">Strategy: DEFENSIVE</option>
        <option value="greedy">Strategy: GREEDY</option>
      </select>
      <select id="ab-f-regime">
        <option value="">All Regimes</option>
        {regime_options}
      </select>
      <label class="filter-check">
        <input id="ab-f-flip" type="checkbox"> Flipped Verdicts Only
      </label>
      <input id="ab-f-search" type="search" placeholder="Filter by ID, summary, or liquidation note..." style="flex:1; min-width:180px;">
      <span id="ab-f-count" class="badge" style="align-self:center;">0 shown</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Scenario</th><th>Timestamp UTC</th><th>Regime</th><th class="num">Price</th>
          <th>No-Liq Verdict / R</th><th>With-Liq Verdict / R</th><th>Effect</th><th class="num">ΔR</th>
        </tr>
      </thead>
      <tbody id="ab-inspector-body"></tbody>
    </table>
  </section>
</div>

<script id="ab-data" type="application/json">{embedded_ab_rows}</script>
<script>
(function() {{
  const rows = JSON.parse(document.getElementById("ab-data").textContent || "[]");
  const tbody = document.getElementById("ab-inspector-body");
  const fStrat = document.getElementById("ab-f-strat");
  const fRegime = document.getElementById("ab-f-regime");
  const fFlip = document.getElementById("ab-f-flip");
  const fSearch = document.getElementById("ab-f-search");
  const fCount = document.getElementById("ab-f-count");
  let openId = null;

  function esc(s) {{
    return String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[c]);
  }}

  function fmtR(v) {{
    const n = Number(v);
    if (!Number.isFinite(n)) return "-";
    return (n >= 0 ? "+" : "") + n.toFixed(2) + "R";
  }}

  function fmtPrice(v) {{
    const n = Number(v);
    return Number.isFinite(n) ? "$" + n.toLocaleString(undefined, {{minimumFractionDigits:2, maximumFractionDigits:2}}) : "-";
  }}

  function verdictBadge(v) {{
    const cls = v === "GO LONG" ? "badge-pass" : (v === "GO SHORT" || v === "SCHEMA_ERROR") ? "badge-neg" : "badge-neutral";
    return "<span class='badge " + cls + "'>" + esc(v || "-") + "</span>";
  }}

  function effectBadge(eff, flipped) {{
    if (!flipped && (!eff || eff === "UNCHANGED")) {{
      return "<span class='badge badge-neutral'>UNCHANGED</span>";
    }}
    const cls = eff === "HELPED" ? "badge-pass" : eff === "HURT" ? "badge-neg" : "badge-neutral";
    return "<span class='badge " + cls + "'>" + esc(eff || "NEUTRAL") + "</span>";
  }}

  function extractStrat(row, strat) {{
    if (row.strategies && row.strategies[strat]) return row.strategies[strat];
    if (row[strat]) return row[strat];
    return row;
  }}

  function render() {{
    const strat = fStrat.value;
    const reg = fRegime.value;
    const flipOnly = fFlip.checked;
    const q = fSearch.value.trim().toLowerCase();

    const filtered = rows.filter(r => {{
      if (r.strategy && r.strategy !== strat) return false;
      const st = extractStrat(r, strat);
      if (!st) return false;
      if (reg && r.regime !== reg) return false;
      const flipped = Boolean(st.flipped ?? (st.no_liq_verdict !== st.with_liq_verdict));
      if (flipOnly && !flipped) return false;
      if (q) {{
        const hay = [
          r.scenario_id, r.timestamp_utc, r.regime, r.liq_summary,
          st.no_liq_summary, st.with_liq_summary, st.no_liq_verdict, st.with_liq_verdict
        ].filter(Boolean).join(" ").toLowerCase();
        if (!hay.includes(q)) return false;
      }}
      return true;
    }});

    fCount.textContent = filtered.length + " / " + rows.length + " shown";
    tbody.innerHTML = "";

    filtered.forEach(r => {{
      const st = extractStrat(r, strat);
      const flipped = Boolean(st.flipped ?? (st.no_liq_verdict !== st.with_liq_verdict));
      const noV = st.no_liq_verdict || "-";
      const withV = st.with_liq_verdict || "-";
      const noR = st.no_liq_r != null ? Number(st.no_liq_r) : 0;
      const withR = st.with_liq_r != null ? Number(st.with_liq_r) : 0;
      const dR = st.delta_r != null ? Number(st.delta_r) : (withR - noR);
      const dCls = dR > 0 ? "pos" : dR < 0 ? "neg" : "muted";
      const eff = st.verdict_effect || (flipped ? (dR > 0 ? "HELPED" : dR < 0 ? "HURT" : "NEUTRAL") : "UNCHANGED");

      const tr = document.createElement("tr");
      tr.className = "inspect-row";
      tr.innerHTML =
        "<td><strong>" + esc(r.scenario_id) + "</strong></td>" +
        "<td class='mono-sm'>" + esc(r.timestamp_utc) + "</td>" +
        "<td>" + esc(r.regime) + "</td>" +
        "<td class='num'>" + fmtPrice(r.price) + "</td>" +
        "<td>" + verdictBadge(noV) + " <span class='mono-sm muted'>" + fmtR(noR) + "</span></td>" +
        "<td>" + verdictBadge(withV) + " <span class='mono-sm muted'>" + fmtR(withR) + "</span></td>" +
        "<td>" + effectBadge(eff, flipped) + "</td>" +
        "<td class='num " + dCls + "'>" + fmtR(dR) + "</td>";
      tr.addEventListener("click", () => {{
        openId = openId === r.scenario_id ? null : r.scenario_id;
        render();
      }});
      tbody.appendChild(tr);

      if (openId === r.scenario_id) {{
        const dr = document.createElement("tr");
        dr.className = "drawer-row";
        const noOutcome = [st.no_liq_action, st.no_liq_result].filter(Boolean).join(" / ") || "-";
        const withOutcome = [st.with_liq_action, st.with_liq_result].filter(Boolean).join(" / ") || "-";
        dr.innerHTML = "<td colspan='8'><div class='drawer-grid'>" +
          "<div class='drawer-box'><h4>No-Liq (2-Subagent Baseline)</h4>" +
            "<div>" + verdictBadge(noV) + " <span class='mono-sm'>" + esc(noOutcome) + " (" + fmtR(noR) + ")</span></div>" +
            "<p style='margin:6px 0 0'>" + esc(st.no_liq_summary || "No summary recorded.") + "</p></div>" +
          "<div class='drawer-box'><h4>With-Liq (3-Subagent Pipeline)</h4>" +
            "<div>" + verdictBadge(withV) + " <span class='mono-sm'>" + esc(withOutcome) + " (" + fmtR(withR) + ")</span></div>" +
            "<p style='margin:6px 0 0'>" + esc(st.with_liq_summary || "No summary recorded.") + "</p></div>" +
          "<div class='drawer-box'><h4>Liquidation Heatmap Context</h4>" +
            "<div class='mono-sm muted'>Feed: " + esc(r.liquidation_source || "-") +
            (r.atr_15m_pct != null ? " | 15m ATR: " + Number(r.atr_15m_pct).toFixed(2) + "%" : "") + "</div>" +
            "<p style='margin:6px 0 0'>" + esc(r.liq_summary || "No liquidation observer summary.") + "</p></div>" +
          "</div></td>";
        tbody.appendChild(dr);
      }}
    }});
  }}

  [fStrat, fRegime, fFlip].forEach(el => el.addEventListener("change", render));
  fSearch.addEventListener("input", render);
  render();
}})();
</script>"""

    prov_left = "INDEPENDENT 30-DAY LIQUIDATION A/B COMPARISON · REAL BTC/USDT:USDT OUT-OF-SAMPLE · NEVER MIX WITH output_alpha/"
    prov_right = f"MATCHED={matched_snapshots} | WINDOW={win_start}..{win_end} | LIQ_FEED={liq_source}"
    return _html_shell("Bitcoin AI CLI — 30-Day Liquidation A/B Comparison Report", prov_left, prov_right, body_html)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render editorial HTML viability or A/B comparison report.")
    parser.add_argument("--mode", choices=("standard", "ab"), default="standard")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--params", type=Path, default=PARAMS_FILE)
    parser.add_argument("--backtest", type=Path, default=None)
    parser.add_argument("--eval", type=Path, default=None)
    parser.add_argument("--ab-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "ab":
        if not args.ab_json:
            parser.error("--ab-json is required when --mode ab")
        ab_data = json.loads(args.ab_json.read_text(encoding="utf-8"))
        doc = render_ab_comparison_html(ab_data)
        out_path = args.out or (REPO_ROOT / "research" / "results" / "ab_comparison_report.html")
    else:
        if not (args.dataset and args.backtest and args.eval):
            parser.error("--dataset, --backtest, and --eval are required when --mode standard")
        dataset = load_dataset(args.dataset)
        params = json.loads(args.params.read_text(encoding="utf-8"))
        validation = compare_dataset_to_baseline(dataset, params)
        backtest = json.loads(args.backtest.read_text(encoding="utf-8"))
        evaluation = json.loads(args.eval.read_text(encoding="utf-8"))
        doc = render_html_report(dataset, validation, backtest, evaluation)
        out_path = args.out or (REPO_ROOT / "research" / "results" / "synthetic_viability_report.html")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(doc, encoding="utf-8", newline="\n")
    print(f"Rendered HTML report -> {out_path} ({len(doc):,} bytes)")


if __name__ == "__main__":
    main()
