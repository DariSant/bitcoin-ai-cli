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
| **Phase 6** | Oracle Cloud (`eu-madrid-1`) deployment, `systemd` timers, `1.0` freeze | Next | [`EXECUTION_PLAN.md#L121-L129`](EXECUTION_PLAN.md#L121-L129) |
