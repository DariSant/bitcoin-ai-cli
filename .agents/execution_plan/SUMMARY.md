# Execution Plan Summary

Read this index first, then open only the relevant section of [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md).

| Phase | Scope | Status | Section Link |
|---|---|---|---|
| **Phase 0** | `.agents/` workspace restructure, skill authoring & remove root vestiges | Done | [`EXECUTION_PLAN.md#L7-L26`](EXECUTION_PLAN.md#L7-L26) |
| **Phase 1** | `$0` Liquidation Heatmap feasibility probe (`15m` & `4h` Binance/OKX) | Done | [`EXECUTION_PLAN.md#L30-L42`](EXECUTION_PLAN.md#L30-L42) |
| **Phase 2** | Futures data (`binanceusdm`), pure `liquidation.py`, `quota_router.py`, skill loader | Done | [`EXECUTION_PLAN.md#L46-L58`](EXECUTION_PLAN.md#L46-L58) |
| **Phase 3** | Autonomous `run` cycle, 3-subagent Orchestrator, schema v2, single ledger | Done | [`EXECUTION_PLAN.md#L62-L74`](EXECUTION_PLAN.md#L62-L74) |
| **Phase 4** | Read-only info CLI (`status`, `history`, `last`), test suite rebuild, `README.md` | Done | [`EXECUTION_PLAN.md#L78-L94`](EXECUTION_PLAN.md#L78-L94) |
| **Phase 5** | 1m+tick resolution, fees/funding, equity sizing, activity gate, synthetic suite & HTML report | Done | [`EXECUTION_PLAN.md#L98-L117`](EXECUTION_PLAN.md#L98-L117) |
| **Phase 6** | Oracle Cloud deployment (`eu-madrid-1`), `systemd` timers | Next: deploy for the paper study (see Testing Plan §7) | [`EXECUTION_PLAN.md#L121-L129`](EXECUTION_PLAN.md#L121-L129) |
| **Study** | 28-day paired-arm paper study on Oracle: AI vs baselines, with/without liquidation, premium vs Flash-Lite | Planned (branch `test/oracle-paper-study`) | [`TESTING_PLAN.md`](TESTING_PLAN.md) |
| **`1.0` freeze** | Lock `strategy_version = "1.0"` | After the study's day-28 decision (moved out of Phase 6) | — |

Status check 2026-12-04: Phases 0–5 verified in code. Leftovers: `pandas-ta` still a dependency (optional item); the "90% budget cap" item was superseded by `quota_router.py`; `config.BETA_DIR` and its comment (`config.py:277`) are dead code. Interim: Windows Task Scheduler `BTC_CLI\paper_run` runs the cycle locally until Oracle is up.
