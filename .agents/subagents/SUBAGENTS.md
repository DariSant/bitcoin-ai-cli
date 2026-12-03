# Subagents & Ownership

## 1. Runtime Trading Agents (Gemini Pipeline)

The CLI runs **3 independent Subagents** on closed market data (`4h` + `15m`), then passes their validated JSON reports to the **Orchestrator** (run in Defensive and Greedy modes). Pure Python (`trade_operator.py`) computes all entry, stop, target validation, sizing, and PnL math.

| Agent | Role & Scope | Inputs | Output Schema (`btc_cli/agents.py`) | Skill Set |
|---|---|---|---|---|
| **Technical Analyst** | Structure, EMA alignment (`34`/`89`/`144`), RSI momentum (`13`/`47`), swing levels | `4h` + `15m` technical payload | `TechnicalSchema` | [`technical-analyst`](../skills/technical-analyst/SKILL.md) |
| **Volume & Liquidity Analyst** | Volume vs. VMA 20, POC/VAH/VAL transitions, primary magnet draw | `4h` + `15m` volume payload | `VolumeSchema` | [`volume-liquidity`](../skills/volume-liquidity/SKILL.md) |
| **Liquidation Heatmap Observer** | Closest unswept long/short liquidation clusters (`15m` & `4h`), OI/crowding bias, squeeze risk | `4h` + `15m` liquidation nodes + funding/OI | `LiquidationSchema` | [`liquidation-heatmap-observer`](../skills/liquidation-heatmap-observer/SKILL.md) |
| **Orchestrator (Defensive)** | Capital-preservation portfolio verdict (`GO LONG` / `GO SHORT` / `SIT ON HANDS`) | All 3 subagent reports + current price | `OrchestratorSchema` | [`orchestrator-defensive`](../skills/orchestrator-defensive/SKILL.md) |
| **Orchestrator (Greedy)** | Asymmetric R:R portfolio verdict (`GO LONG` / `GO SHORT` / `SIT ON HANDS`) | All 3 subagent reports + current price | `OrchestratorSchema` | [`orchestrator-greedy`](../skills/orchestrator-greedy/SKILL.md) |

**Failure Policy:**
- If any subagent fails (both models unreachable or invalid JSON schema), abort the analysis cycle with exit code `1` (open-trade resolution still completes).
- If one Orchestrator strategy (`defensive` or `greedy`) fails, skip only that strategy, continue the other, and exit `1`.

---

## 2. Development Subagents (Coding & Verification)

Used when parallelizing implementation or audit tasks under `.agents/AGENTS.md` §9.

| Role | Workspace Mode | Owned Files | Required Skills | Verification Gate |
|---|---|---|---|---|
| `data-engine` | `share` | `btc_cli/data.py`, `btc_cli/liquidation.py`, `btc_cli/indicators.py`, `tests/test_data.py`, `tests/test_liquidation.py` | `trading-domain-standards` | `uv run pytest tests/test_data.py tests/test_architecture.py` |
| `agents-pipeline` | `share` | `btc_cli/agents.py`, `btc_cli/pipeline.py`, `btc_cli/storage.py`, `.agents/skills/*/SKILL.md` | `trading-domain-standards` | `uv run pytest tests/test_agents.py tests/test_pipeline.py tests/test_storage.py` |
| `cli-reporting` | `share` | `btc_cli/cli.py`, `btc_cli/report.py`, `btc_cli/console.py`, `README.md`, `tests/test_cli.py` | `trading-domain-standards` | `uv run pytest tests/test_cli.py` + `mock` commands |
| `qa-verifier` | `inherit` (read-only) | None (audits diffs, runs full test gates, reports findings) | `trading-domain-standards` | Full `uv run pytest` + `mock_long.json` + `mock_short.json` + `git status` |
