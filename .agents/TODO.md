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
- [x] Commit Phase 0 + Phase 1 (`9a57ded`) on `refactor/v2-autonomous-agents`.

## Phase 2 — Futures Data, Pure Liquidation Engine, Quota Router & Skill Loader

- [x] Add `[gemini_routing]` & `[gemini_model_limits]` to `config.toml` / `btc_cli/config.py`, isolate `QUOTA_STATE_FILE` in `tests/conftest.py`, and test validation in `tests/test_config.py`.
- [x] Create pure `btc_cli/liquidation.py` (`tests/test_architecture.py` `PURE_MODULES`) + `tests/test_liquidation.py`.
- [x] Create deterministic `btc_cli/quota_router.py` (4-tier Daily Organizational Chart built at `America/Los_Angeles` reset, `12:00–22:00 Europe/Paris` peak allocation for Orchestrator + Subagents, `tier_3_wide` fallback) + `tests/test_quota_router.py`.
- [x] Update `check-setup` in `btc_cli/pipeline.py` to validate all 4 tiers (`tier_0`..`tier_3_wide`) and warn on unassigned text models.
- [x] Commit Phase 2 (`9533b95`) on `refactor/v2-autonomous-agents`.

## Phase 3 — Autonomous Cycle Engine (`run`) & 3-Subagent Orchestrator

- [x] Add `LAST_RUN_FILE`, `V2_SCHEMA_VERSION`, `.gitignore` entries, and `FakeExchange` ticker/funding defaults.
- [x] Add `sanitize_symbol`, schema v0/v1/v2 readers, `log_cycle_v2`, `decisions.jsonl`, and `last_run.json` helpers in `btc_cli/storage.py`.
- [x] Add `query_llm_with_quota` to `btc_cli/agents.py` and `render_liquidation_report` / `render_orchestrator_report` to `btc_cli/console.py`.
- [x] Implement `run_cycle` in `btc_cli/pipeline.py` and `@app.command("run")` in `btc_cli/cli.py` (single ledger per strategy, never switching to `output_beta`).
- [x] Add `tests/test_run_cycle.py` + `tests/test_storage.py` v2 tests and run full verification gates.
- [x] Commit Phase 3 (`6aed8cc`) on `refactor/v2-autonomous-agents`.

## Phase 4 — Read-Only Information CLI & Test Suite Rebuild

- [x] Bump `SCHEMA_VERSION = 2` and add pure `btc_cli/report.py` (`tests/test_architecture.py` `PURE_MODULES`) + `tests/test_report.py`.
- [x] Add read-only storage loaders (`load_open_trades`, `load_trade_histories`, `read_latest_analysis`) and `QuotaCoordinator(..., read_only=True)`.
- [x] Add `render_status_dashboard`, `render_history_table`, `run_status_dashboard`, `run_history`, `run_last`, remove legacy v1 commands (`analyze`, `operate`, `auto`, `ask`, `commands`).
- [x] Retire `tests/characterization/`, move reusable helpers to `tests/helpers.py`, rebuild top-level tests + `tests/test_info_cli.py`, and rewrite `README.md`.
- [x] Run Phase 4 verification gates (`uv run pytest`, `TZ=EST5`, `--help`, `mock`, scratch `status`).
- [x] Add futures & closed-candle helpers to `btc_cli/data.py` + `tests/test_data.py`.
- [x] Add non-text model filter, runtime skill loader, `LiquidationSchema`, and 3-subagent Orchestrator prompt builder to `btc_cli/agents.py` + tests in `tests/test_agents.py` & `tests/test_check_setup.py`.
- [x] Run Phase 2 verification gates (`uv run pytest`, `TZ=EST5`, `mock_long.json`, `mock_short.json`, `git status`).

## Phase 5A — Trading Correctness, Costs, Sizing, Activity Gate & 1m+Tick Resolution

- [x] Update `config.toml` / `btc_cli/config.py` (`binanceusdm`, `[costs]`, leverage/net-R:R/reach/cost-R limits, `[activity_gate]`, `STRATEGY_VERSION = "0.3"`) + `tests/test_config.py`.
- [x] Upgrade `btc_cli/indicators.py` (ATR-scaled Volume Profile spread across candle range & contiguous VA expansion, full raw float precision, seasonal `compute_rvol`, `evaluate_activity_gate`) + `tests/test_indicators.py`.
- [x] Upgrade `btc_cli/trade_operator.py` (`current_equity`, 1% equity sizing + 3x leverage cap, 4H ATR stop floor, fees/slippage net R:R, target reach & cost-in-R rejections, `candidate_targets`) + `tests/test_trade_operator.py`.
- [x] Add paginated 1m candles, tick fetcher, and funding history in `btc_cli/data.py` + `resolve_trade` (`UNRESOLVED` / `UNRESOLVED_DATA_GAP`, `TIME_EXIT`, MAE/MFE, net PnL & R-multiple) in `btc_cli/ledger.py`.
- [x] Wire Activity Gate, equity sizing, 1m+tick resolution, stale-gate `check-setup` warning, and UTC rotating `logs/app.log` into `pipeline.py` / `logging_setup.py` / `console.py` and run full Section 8 gates.

## Phase 5B — Synthetic Data Harness, Mechanical Backtest & Editorial HTML Report

- [x] Add `.gitignore` exclusions (`synthetic_data/output/`, `synthetic_data/.cache/`, `research/eval_cache/`) and `.agents/skills/report-design-taste/SKILL.md`.
- [x] Build `synthetic_data/` (`builders.py`, `calibrate.py`, `generate.py`, `validate.py`, `make_scenarios.py`, `params/btc_usdtm_baseline.json`, and 6 committed `scenarios/*/expected.json` fixtures) + `FakeExchange.load_scenario`.
- [x] Build Layer 1 `research/backtest_rules.py`, Layer 2/3 cached `research/eval_models.py`, and editorial HTML generator `research/render_report.py`.
- [x] Add `tests/test_synthetic_data.py`, generate 60-day preview dataset + dry-run HTML viability report (`research/results/synthetic_viability_report.html`), and run all Section 8 gates.
- [x] Wire Python `candidate_targets` (`estimated_net_rr` / `clears_min_rr`) into `volume-liquidity` & Orchestrator prompts to eliminate avoidable `RR_TOO_LOW` rejections, and add public OOS historical replay loader (`research/fetch_history_dataset.py`).

## Phase 6 — Oracle Cloud Deployment & `1.0` Freeze *(Next)*

- [ ] Provision `eu-madrid-1` ARM64 VM, add `deploy/` systemd service/timers, Telegram alerts, healthchecks heartbeat, and lock `strategy_version = "1.0"`.
