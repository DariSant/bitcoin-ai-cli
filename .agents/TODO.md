# TODO — Active Execution Queue

Live checklist for the current step (`.agents/AGENTS.md` §4). Completed items stay checked until `/wrap_up`.

## Phase 0 — Workspace & `.agents/` Governance Restructure

- [x] Fast-forward `main` to `feat/check-setup`, push `main`, and branch `refactor/v2-autonomous-agents`.
- [x] Create `.agents/AGENTS.md`, `PROJECT_HISTORY.md`, `TODO.md`, `execution_plan/{SUMMARY,EXECUTION_PLAN}.md`, and `subagents/SUBAGENTS.md`.
- [x] Create all 7 skills under `.agents/skills/*/SKILL.md` (lowercase-hyphen folders matching YAML `name:`).
- [x] Remove root vestiges (`AGENTS.md`, `TODO.md`, `CHANGELOG.md`, `LESSONS.md`).

## Phase 1 — $0 Liquidation Heatmap Feasibility Probe

- [x] Write `research/liquidation_heatmap_study.py` (public Binance `binanceusdm` + `/futures/data/*` + OKX backup; 0 Gemini calls).
- [x] Run `uv run research/liquidation_heatmap_study.py` and verify `research/results/liquidation_heatmap_2026-12-03.md` reports `15m` & `4h` unswept clusters.
- [x] Run Phase 0/1 verification gates (`uv run pytest`, `mock_long.json`, `mock_short.json`, skill/link checks, `git status`).
