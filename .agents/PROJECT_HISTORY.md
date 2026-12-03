# Project History

Completed milestones and architectural decisions, newest first. Updated only during `/wrap_up` (`.agents/AGENTS.md` §4–5).

---

## 2026-12-03 — M1 Landed on `main` & v2 Autonomous Scope Pivot

- **Merged M1 + `0.2` baseline into `main`:** Fast-forwarded `main` from `e5e8648` to `fe42ff0` (20 commits: `.gitattributes`, Gemini error/retry/reply-validation hardening, Binance retries, unified `mock` Operator math, bounded time-based analysis selection, `gemini-3.1-flash-lite` fallback at `strategy_version = "0.2"`, and `check-setup`). Pushed `main` to `origin` and branched `refactor/v2-autonomous-agents`.
- **v2 Scope Pivot Approved (owner):**
  - Reorganize governance into `.agents/` (`AGENTS.md`, `PROJECT_HISTORY.md`, `TODO.md`, `execution_plan/`, `subagents/`, `skills/`), removing root duplicates (`AGENTS.md`, `TODO.md`, `CHANGELOG.md`, `LESSONS.md`).
  - Move runtime trading agent prompts into `.agents/skills/*/SKILL.md`.
  - Rename Manager → **Orchestrator** (retaining Defensive & Greedy A/B strategies), fed by **3 subagents**: Technical Analyst, Volume & Liquidity Analyst, and a new **$0 Liquidation Heatmap Observer** covering **15m and 4h** closest unswept liquidation clusters.
  - Pivot the CLI to a single autonomous/on-demand `run` command plus read-only information commands (`status` showing last check age, active trades, Day/Month/Year/All-Time P&L; `history`; `last`; keeping `check-setup` and `mock`).

---

## 2026-11-23 — Strategy 0.2 Fallback & `check-setup`

- Switched Gemini fallback model from `gemini-2.5-flash` (20 RPD) to `gemini-3.1-flash-lite` (500 RPD free-tier pool) and bumped `STRATEGY_VERSION` to `"0.2"` (branch `feat/fallback-gemini-3.1-flash-lite`).
- Added `check-setup` command (`feat/check-setup`): verifies both configured Gemini models are served, suggests newer stable upgrades, warns on stale `[gemini_quota]` snapshots, and logs `QuotaFailure` details on 429 errors (210 offline tests).
- Saved AI Studio free-tier limits baseline to `research/results/gemini_quotas_2026-11-23.txt`.

---

## 2026-10-07 — M1 Robustness Groundwork & Package Split

- **Phase 0 Package Split (`refactor/btc-cli-package`):** Added 43 offline characterization tests and snapshots (`test/characterization-tests`), then split monolithic `app.py` into `btc_cli/` (`cli`, `pipeline`, `console`, `config`, `data`, `indicators`, `agents`, `trade_operator`, `ledger`, `storage`, `logging_setup`) with zero behaviour change.
- **Record Versioning (`feat/record-versioning`):** Added `schema_version = 1`, `strategy_version`, UTC timestamps, `exchange`, `market_type`, `models_used` per agent call, and trade-to-analysis linkage (`trade_id`, `analysis_file`, `analysis_run_id`).
- **Storage & Concurrency Safety (`fix/safe-storage`, `fix/run-lock`, `fix/project-root-paths`, `refactor/config-toml`):** Atomic JSON writes (`os.replace`), read-only protection for damaged ledger/history files, trade-id deduplication, cross-platform OS file lock (`run.lock`, exit code 3 on overlap), `config.toml` with startup validation, absolute project-root paths, and `BTC_CLI_DATA_DIR` override.
- **Reliability & Math Parity (`M1`):** Non-zero exit codes on total AI failure (`fix/ai-failure-exit-code`), Gemini 60s timeout + retries + sticky fallback (`fix/gemini-error-handling`), Pydantic reply schema validation (`fix/validate-ai-replies`), shared Binance client with retries (`fix/binance-retries`), unified `mock` math (`fix/mock-uses-operator-math`), bounded time-based analysis lookup (`fix/operate-picks-analysis-by-time`), `.gitattributes` LF enforcement (`chore/gitattributes`).
- **Research:** Completed tick-data availability study (`research/tick_data_study.py`, report `research/results/tick_data_2026-10-07.md`) confirming Binance USDT-M REST (48h) + daily archives (`data.binance.vision`) give complete 1m/tick coverage, with OKX recommended as backup. Created `synthetic_data/` implementation plan.

---

## 2026-10-04 — Strategy Design & Activity Gate Baseline

- Owner locked core v1 strategy targets: USDT-M perpetual futures (`binanceusdm`, `BTC/USDT:USDT`, ~0.05% taker fee + funding, 3× leverage cap), 1% equity risk sizing, 24h max holding period, R:R ≥ 1.5 net after fees, target ≤ 3 × 4H ATR, single ledger per strategy, and 30-minute run cadence.
- Created `research/activity_gate_study.py` and baseline report (`research/results/activity_gate_2026-10-04.md`): seasonal RVOL < 0.5, 15m ATR < 0.15%, 4H ATR < 0.60%, and cost > 0.30R block 22.0% of low-edge decision points.

---

## 2026-03 to 2026-04 — Prototype Foundations

- Built initial `app.py` Typer CLI with `ccxt` Binance spot data, EMA/RSI/ATR/Volume Profile indicators, 3-agent Gemini pipeline (`Agent 1` Technical, `Agent 2` Volume, `Agent 3` Defensive/Greedy Manager), pure-Python Operator (`Agent 4`), `mock` harness, and JSON paper ledgers.
