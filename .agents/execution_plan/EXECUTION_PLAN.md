# Execution Plan — Bitcoin AI CLI (v2 Autonomous Architecture)

Master roadmap covering the v2 restructure (`.agents/`, skill-driven prompts, 3-subagent Orchestrator with $0 Liquidation Heatmap Observer, autonomous `run` engine, read-only info CLI), followed by core trading correctness and Oracle Cloud deployment.

---

## Phase 0 — Workspace & `.agents/` Governance Restructure

**Goal:** Replace heavy root governance files with a slim, modular `.agents/` structure and extract all runtime trading agent prompts into `.agents/skills/`.

- **Deliverables:**
  - `.agents/AGENTS.md` (slim operating rules adapted from owner template + essential safety/math/git guardrails + trading agent roster).
  - `.agents/PROJECT_HISTORY.md` (migrated chronological milestones from `CHANGELOG.md`).
  - `.agents/TODO.md` (live execution checklist for active tasks only).
  - `.agents/execution_plan/EXECUTION_PLAN.md` & `.agents/execution_plan/SUMMARY.md`.
  - `.agents/subagents/SUBAGENTS.md` (runtime trading agents + coding subagent boundaries).
  - `.agents/skills/`:
    - `technical-analyst/SKILL.md`
    - `volume-liquidity/SKILL.md`
    - `liquidation-heatmap-observer/SKILL.md`
    - `orchestrator-defensive/SKILL.md`
    - `orchestrator-greedy/SKILL.md`
    - `trading-domain-standards/SKILL.md` (consolidated platform & code traps from `LESSONS.md`)
    - `wrap-up/SKILL.md`
  - Remove root duplicates: `AGENTS.md`, `TODO.md`, `CHANGELOG.md`, `LESSONS.md`.
- **Gate:** `uv run pytest` (all 210 existing tests pass), `mock_long.json` & `mock_short.json` succeed, skill frontmatter names match directories, `SUMMARY.md` links verified.

---

## Phase 1 — $0 Liquidation Heatmap Feasibility Probe

**Goal:** Prove whether free public Binance USDT-M Futures endpoints (and OKX backup) provide sufficient Open Interest, Long/Short ratio, Taker volume, and Funding data to compute reliable `15m` and `4h` unswept liquidation cluster nodes at `$0` API cost.

- **Deliverables:**
  - `research/liquidation_heatmap_study.py` (standalone public-data probe; 0 Gemini calls, 15s timeouts + retries).
  - `research/results/liquidation_heatmap_2026-12-03.md` (endpoint status, depth, latency, live `15m` & `4h` closest unswept long/short liquidation clusters, feasibility verdict).
- **Method:**
  1. Fetch `15m` (500 bars) and `4h` (180 bars) OHLCV via `ccxt.binanceusdm()` (closed candles only).
  2. Fetch public `/futures/data/openInterestHist`, `topLongShortPositionRatio`, `globalLongShortAccountRatio`, `takerlongshortRatio`, funding rate, and near-price orderbook.
  3. Probe OKX (`BTC-USDT-SWAP`) public OI & ratio endpoints as backup.
  4. Project leveraged liquidation prices (`100x`, `50x`, `25x`, `10x`, `5x` with MMR) from positive-OI-delta bars, run a chronological forward-sweep invalidation pass (removing clusters breached by later candle highs/lows), and aggregate surviving clusters into ATR-scaled price bins.
- **Gate:** Script executes cleanly, report confirms endpoints are reachable and non-empty (or reports infeasibility immediately if geo-blocked).

---

## Phase 2 — Futures Data, Pure Liquidation Engine, Quota Router & Skill Loader

**Goal:** Upgrade the market-data layer to USDT-M perpetual futures, build the pure Python liquidation cluster module, add the deterministic Peak-Hours Quota & Model Coordinator, and load all agent prompts dynamically from `.agents/skills/*/SKILL.md`.

- **Files Touched:**
  - `btc_cli/config.py`, `config.toml`: add non-frozen `[gemini_tiers]` (`tier_0`, `tier_1`, `tier_2`, `tier_3_wide`), `[gemini_routing]` (`14:00–19:00` core peak / `12:00–22:00` outer peak `Europe/Paris`, `America/Los_Angeles` reset, 30m cadence), and `[gemini_model_limits]`; expose `QUOTA_STATE_FILE`.
  - `btc_cli/quota_router.py` *(new deterministic module)*: single-account 4-tier `QuotaCoordinator` building a 48-slot Daily Organizational Chart at each Pacific midnight reset (`tier_0` `gemini-4-hydrogen` → core peak Orchestrator, `tier_1` `gemini-3.8-flash` → outer peak Orchestrator, `tier_2` `3.6-flash`/`3-flash`/`2.5-flash` → peak Subagents, `tier_3_wide` `3.5-flash-lite`/`3.1-flash-lite` → off-peak & universal fallback) with automatic downward cascade and alerts on model changes/exhaustion.
  - `btc_cli/pipeline.py` (`check-setup`) & `btc_cli/agents.py` (`list_generate_models`): bypass image/translation/TTS/audio/embedding/robotics models, check all 4 tiers, and surface newly available unassigned text models.
  - `btc_cli/data.py`: add USDT-M perpetual futures helpers (`binanceusdm`, `BTC/USDT:USDT`, OKX backup), **closed-candle filtering** (drop unfinished last candle), live price ticker (`fetch_ticker`), and public futures OI / L/S / taker fetchers with `with_retries` (keeping legacy spot functions intact until Phase 3).
  - `btc_cli/liquidation.py` *(new pure module)*: takes closed OHLCV + OI/ratios for `15m` and `4h`; outputs closest unswept liquidation nodes above (short liquidations) and below (long liquidations) price, distance %, cluster strength, dominant leverage tier, and crowding bias. Must pass `tests/test_architecture.py` (pure: no network, disk, or printing).
  - `btc_cli/agents.py`: filter non-text/image/translation/TTS/audio/live/embedding/robotics models out of `list_generate_models`; load system/role instructions from `.agents/skills/<name>/SKILL.md` at runtime; add `LiquidationSchema` and aliases (`TechnicalSchema`, `VolumeSchema`, `OrchestratorSchema`); fix prompt field mismatches (`va_status`, `dist_poc_percent`); add 3-subagent Orchestrator prompt builder.
  - `tests/`: add unit tests for `liquidation.py`, `quota_router.py`, closed-candle filtering, futures fetchers, non-text model filtering, and skill loading; isolate `QUOTA_STATE_FILE` and `_futures_exchanges` in `tests/conftest.py`.
- **Gate:** `uv run pytest` passes offline across timezones; `tests/test_architecture.py` verifies `liquidation.py` is pure; `mock_long.json` & `mock_short.json` succeed.

---

## Phase 3 — Autonomous Cycle Engine (`run`) & 3-Subagent Orchestrator

**Goal:** Collapse manual `analyze`/`operate`/`auto` flows into one headless autonomous cycle (`run`) and wire the 3-subagent → Orchestrator → Operator pipeline with unified per-strategy ledgers.

- **Wire Contracts:**
  - `SCHEMA_VERSION = 2` in `btc_cli/storage.py`: analysis records store `raw_market_data` (`4h`, `15m`, `liquidation_15m`, `liquidation_4h`), `subagents` (`technical`, `volume_liquidity`, `liquidation_heatmap`), and `orchestrator_synthesis`. Readers keep backward compatibility for schema `0` and `1` (`agent_3_synthesis`).
  - `last_run.json` heartbeat written atomically in `DATA_DIR` on every `run` (UTC timestamp, outcome/verdict per strategy, model/exchange used, error summary if any).
  - **Single ledger per strategy:** end the `output_alpha/` vs `output_beta/` ledger split; keep one ledger & history per strategy (`defensive`, `greedy`), tagging every record with `models_used` (`output_beta` retained only as legacy read-only if present).
- **Files Touched:**
  - `btc_cli/pipeline.py`: replace `run_status`/`run_analyze`/`run_operate` with unified `run_cycle(symbol, run_def, run_greed)`: acquire `run.lock` → resolve open trades → fetch data & live price once → check activity gate (once implemented in Phase 5) → run 3 subagents (Tech, Volume, Liquidation) → run Defensive/Greedy Orchestrators → run `trade_operator.compute_order` → persist records + `last_run.json`. Delete obsolete 10-min staleness & `latest_analysis` directory scanning.
  - `btc_cli/console.py`: add `render_liquidation_report`, rename `render_manager_report` → `render_orchestrator_report`.
  - `btc_cli/storage.py`: atomic `last_run.json` read/write, schema v2 record writer + v0/v1 reader fallback, structured decision/rejection records.
- **Gate:** `uv run pytest` passes; simulated full autonomous cycle test writes valid schema v2 records and `last_run.json` in `tmp_path`.

---

## Phase 4 — Read-Only Information CLI & Test Suite Rebuild

**Goal:** Replace manual trading commands with safe, read-only reporting commands and rebuild tests/docs for the v2 CLI surface.

- **Target CLI Commands (`btc_cli/cli.py`):**
  - `run [SYMBOL] [--def | --greed]` — Executes one full autonomous cycle (used by `systemd` timer or on-demand manual check). Takes `run.lock`.
  - `status` — **Read-only, 0 network, 0 Gemini calls.** Reads `last_run.json`, active `*_paper_ledger.json`, and `*_trade_history.json` to display: time elapsed since last market check, open position(s) with entry/SL/TP/R:R/age, and **P&L summary for Today, This Month, This Year, and All-Time** (in `$` and `R`, per strategy + combined).
  - `history [--strategy | --limit]` — **Read-only.** Formatted table of recent closed trades with result, net PnL, R-multiple, model used, and strategy version.
  - `last` — **Read-only.** Displays the latest saved Orchestrator synthesis and 3 subagent reports.
  - `check-setup` — Kept (checks configured Gemini models & quota freshness).
  - `mock FILENAME` — Kept (offline Operator math check).
  - *Removed:* `analyze`, `operate`, `auto`, `ask`, `commands` (Typer `--help` replaces `commands`).
- **Files Touched:**
  - `btc_cli/cli.py`, `btc_cli/report.py` *(new pure/read-only aggregation helper for Day/Month/Year/Historic P&L)*, `btc_cli/console.py`.
  - `tests/`: rebuild CLI & integration tests for `run`, `status`, `history`, `last`, `check-setup`, `mock`; retire obsolete v1 CLI snapshots.
  - `README.md`: rewrite commands, architecture diagram, and data layout.
- **Gate:** `uv run pytest` (all tests green), `uv run app.py mock mock_long.json`, `uv run app.py mock mock_short.json`, `uv run app.py --help`.

---

## Phase 5 — Trading Correctness, Costs & Risk Hardening

**Goal:** Complete the remaining Phase 1/2/3 correctness fixes required before promoting `strategy_version` from `0.x` warm-up to official `"1.0"` data collection.

1. **Precise 1m + Tick Trade Resolution (`btc_cli/data.py`, `btc_cli/ledger.py`, `synthetic_data/`):**
   - Paginate `1m` candles from entry minute to `now` (no 25h cap, include entry minute).
   - Fetch exchange individual trades (`fetch_trades` / Binance daily archive fallback) for the entry minute (trades after entry time only) and any minute touching both SL and TP.
   - Mark `UNRESOLVED` after 24h missing tick data or `UNRESOLVED_DATA_GAP` on missing minutes (never guess `WIN`/`LOSS`); record `resolution_method`, first crossing trade, and `MAE`/`MFE`.
   - Enforce `MAX_HOLD_HOURS = 24` (`TIME_EXIT` at market close).
   - Implement `synthetic_data/` steps 1–2 (scenario fixtures with known answers) to test resolution offline.
2. **Futures Cost Model & Equity Sizing (`btc_cli/trade_operator.py`, `btc_cli/ledger.py`, `btc_cli/config.py`):**
   - Model `0.05%` taker fee + slippage bps + `fetch_funding_rate_history` payments; record `pnl_gross`, `fees`, `funding`, `pnl_net`, `r_multiple`.
   - Risk `1%` of current equity per strategy (`STARTING_BALANCE + sum(pnl_net)`); cap notional at `MAX_LEVERAGE = 3.0`.
   - Stop floor `max(1 × 15m ATR, 0.5 × 4H ATR)`; Python-computed candidate targets for both directions; enforce `R:R >= 1.5` after fees, target `<= 3 × 4H ATR`, and cost `<= 0.30R`.
   - Remove premature 2-decimal rounding in `indicators.py` (round only on display).
3. **Market Activity Gate & Quota Budget (`btc_cli/pipeline.py`, `btc_cli/indicators.py`, `btc_cli/agents.py`):**
   - Pre-AI gate on closed candles: skip before Gemini calls if seasonal `RVOL < 0.5`, `15m ATR < 0.15%`, or `4H ATR < 0.60%` (record reason).
   - ATR-scaled Volume Profile bins spread across each candle's high–low range, growing Value Area outward from POC.
   - Daily Gemini call budget counter (90% cap on 500 RPD free tier) + UTC rotating `logs/app.log`.
   - Optional non-AI baseline strategy & `pandas-ta` removal (replace 4 indicators in plain `pandas`, drop `numba`/`llvmlite` bloat).

---

## Phase 6 — Oracle Cloud Deployment & `1.0` Freeze

**Goal:** Deploy unattended 30-minute paper-trading collection on Oracle Cloud (`eu-madrid-1`, ARM64) and lock `strategy_version = "1.0"`.

- **Deliverables:**
  - Verify `fapi.binance.com`, `generativelanguage.googleapis.com`, `uv sync --locked`, and `uv run pytest` (exercising Linux `fcntl.flock`) on the VM.
  - `deploy/` systemd units: `btc-cli-run.service` + `btc-cli-run.timer` (`OnCalendar=*:0/30:30`, `TZ=UTC`, `Type=oneshot`, env file `/etc/btc-cli/env` `chmod 600`), daily `check-setup` timer, log rotation, and nightly backup timer.
  - Telegram alerts & healthchecks.io heartbeat on errors, fallbacks, opened/closed trades, and daily summary.
  - Set `strategy_version = "1.0"` and re-enable config freeze guard in `tests/test_config.py`.
