---
name: report-design-taste
description: Editorial quantitative research taste standards for HTML reports. Enforces warm paper-and-ink clarity, tabular numeric alignment, inline SVG charts, zero external CDNs, and strict avoidance of decorative AI slop.
---

# Report Design Taste — Quantitative & Editorial HTML Standards

Every HTML analytics report produced for Bitcoin AI CLI must read like a disciplined institutional quant memo printed on fine paper — never a generic neon SaaS dashboard.

## 1. Visual Tokens & Surface Discipline

- **Canvas & Surfaces:**
  - Page background: warm archival paper `#F7F5F0`
  - Card / table surface: crisp white `#FFFFFF`
  - Subtle inset / drawer surface: `#FAF8F4`
  - Structural borders: `1px solid #E2DDD5` (hairline rules, no thick frames)
  - Primary ink: `#161618`
  - Muted metadata / axis ink: `#5C5A55`
- **Restrained Semantic Polarity (used only for signal, win/loss, and status):**
  - Positive / PASS / WIN: `#0F766E` (tint fill `#ECFDF5`)
  - Negative / FAIL / LOSS: `#B42318` (tint fill `#FEF2F2`)
  - Warning / HOLD / TIME_EXIT: `#B45309` (tint fill `#FFFBEB`)
  - Reference / Tier highlight: `#1D4ED8` (tint fill `#EFF6FF`)

## 2. Typography & Numeric Precision

- **Headings:** Editorial serif stack (`Georgia, "Times New Roman", serif`), tight tracking, crisp rule underneath major section titles (`border-bottom: 1px solid #E2DDD5`).
- **UI & Prose:** Clean humanist sans (`"Inter", "Segoe UI", system-ui, sans-serif`), `14px`–`15px` body with comfortable measure.
- **Metrics & Tables:** Monospace tabular figures (`"JetBrains Mono", "Cascadia Mono", ui-monospace, monospace` with `font-variant-numeric: tabular-nums`) on **every** number, percentage, price, dollar PnL, and R-multiple. Right-align numeric columns (`text-align: right`).

## 3. Anti-Slop Ban List

Never emit any of the following:
- Purple, violet, or neon-cyan gradients or glow effects (`box-shadow` blobs, glassmorphism).
- Emoji icons in section headers or KPI cards.
- Oversized "hero" banners, animated confetti/pulse rings, or fake vanity charts.
- External CDN `<script>` or `<link>` requests (report must render identically offline inside a local browser tab).

## 4. Analytical Honesty & Interactivity

- **Explicit Provenance:** Always pin a top provenance ribbon stating data origin (`SYNTHETIC`), generator name/seed, `strategy_version`, and evaluation mode (`DRY-RUN PREVIEW` vs `LIVE GEMINI`) so synthetic tests can never be confused with live paper trading.
- **Data-Ink Ratio:** Inline SVG charts must carry clean gridlines, a dashed zero-reference baseline where applicable, direct end/peak labels, and concise captions explaining what constitutes pass vs failure.
- **Auditability:** Summary tables must connect to an interactive, filterable Scenario Inspector (vanilla JS, safely escaped embedded JSON) with an expandable drawer showing exact indicators, Subagent reports, Orchestrator verdict, Operator ticket math, and 1m+tick resolution trace.
