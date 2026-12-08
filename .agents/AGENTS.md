# AGENTS.md — Workspace Operating Rules

## 1. Communication Style

- Be concise, direct, and self-explanatory; always prioritize brevity over prose.
- Lead with outcomes, file paths, verification status, or blockers—zero filler.

## 2. Workspace Context & File Map

Antigravity auto-loads `.agents/AGENTS.md` (always-on) and `.agents/skills/*/SKILL.md` (on-demand). Before acting, orient yourself in this order:

1. [`.agents/PROJECT_HISTORY.md`](PROJECT_HISTORY.md) — Recent completed milestones and active architectural context.
2. [`.agents/TODO.md`](TODO.md) — Current execution step and immediate next tasks.
3. [`.agents/execution_plan/SUMMARY.md`](execution_plan/SUMMARY.md) — **Read this summary first** to locate the active phase/step, then read **only the relevant section(s)** of [`.agents/execution_plan/EXECUTION_PLAN.md`](execution_plan/EXECUTION_PLAN.md).
4. [`.agents/subagents/SUBAGENTS.md`](subagents/SUBAGENTS.md) — Subagent roles, ownership boundaries, and skill mappings.

## 3. Ambiguities & Irreversible Actions

- **Never guess.** If requirements, schemas, or edge cases are ambiguous or incomplete, stop and ask concise clarifying questions.
- Wait for explicit user confirmation before executing irreversible, destructive, or architecture-altering actions.

## 4. State Tracking (`TODO.md` & `PROJECT_HISTORY.md`)

- **`TODO.md` (Live):** Mark a task complete (`[x]`) in `.agents/TODO.md` immediately after its verification commands pass. Do not delete completed items mid-session.
- **`PROJECT_HISTORY.md` (Gated):** Do **not** edit `.agents/PROJECT_HISTORY.md` during normal task execution. Update it **only** when `/wrap_up` is triggered.

## 5. `/wrap_up` Protocol

When the user runs `/wrap_up`, execute this exact sequence (see [`.agents/skills/wrap-up/SKILL.md`](skills/wrap-up/SKILL.md)):

1. Append a concise entry to `.agents/PROJECT_HISTORY.md` (date, completed plan steps, key decisions, next step).
2. Clean `.agents/TODO.md` by deleting all completed (`[x]`) tasks and queuing the next step's tasks from `.agents/execution_plan/SUMMARY.md` / `.agents/execution_plan/EXECUTION_PLAN.md`.
3. Run `git status` and `git branch -vv` to verify zero secret or `.env` leaks and inspect the current Git state (uncommitted changes, active branch, ahead/behind `origin`, merged branches).
4. Ask the user what to do with the Git state — **leave unchanged**, **commit**, **merge**, **push**, and/or **delete merged branches** (never run `git commit`, `git merge`, `git push`, or branch deletion without explicit approval) — and ask whether any newly discovered project norm should be added to `.agents/AGENTS.md`.

## 6. Free-First Data & Engineering Resourcefulness

- Maximize data completeness and terminal capabilities at **$0 API cost** using public endpoints, multi-venue fallbacks, caching, and analytical derivations (e.g., local liquidation cluster modeling from public OI, L/S ratios, and OHLCV).
- Never introduce paid APIs, proprietary SDKs, or external SaaS dependencies unless explicitly requested by the user.

## 7. Security, Core Guardrails & Git

- **Zero Secrets:** Never read, write, log, or stage API keys, credentials, or `.env` files. Inspect diffs before any commit.
- **Public Data Only / No Real Trading:** Never place real orders, authenticate with an exchange, or read exchange API keys.
- **Immutable Recorded Data:** Never hand-edit, rename, or overwrite `output_alpha/`, `output_beta/`, ledgers, or trade histories; use atomic writes (`os.replace`), and on corruption preserve bytes, log, and stop.
- **Python Does the Math:** Entry, stop loss, take profit validation, position sizing, fees, PnL, and R-multiples are always computed in Python; AI outputs are schema-validated and bounded.
- **Offline Tests & Quota Safety:** `uv run pytest` stays 100% offline (`tmp_path`, mocked exchange & Gemini); never run live Gemini calls or write to real `output_alpha/` without explicit user go-ahead (use `BTC_CLI_DATA_DIR` for scratch runs).
- **Branch Discipline & User-Gated Commits:** Never commit directly to `main`. Propose a commit when a clean milestone is reached and wait for explicit user approval before running `git commit` or `git push`.
- **Evolving `AGENTS.md`:** Propose high-value norms for `.agents/AGENTS.md` when discovered, ask the user first, and keep approved additions short.

## 8. Milestone Verification & User Checkpoints

- **Gate Verification:** Run all applicable automated checks at every gate and milestone:
  - `uv run pytest`
  - `uv run app.py mock mock_long.json` and `uv run app.py mock mock_short.json`
- **Plain-Language Verification Guide:** After each milestone, explain in plain language what was built and give concrete commands for the user to verify it.

## 9. Multi-Agent Architecture & `/swarm` Workflow

### Runtime Trading Agent Roster

The CLI orchestrates one **Orchestrator** (Defensive & Greedy modes) fed by **3 Subagents**, whose runtime prompts live in `.agents/skills/`:

| Role | Skill Set |
| --- | --- |
| Orchestrator (Defensive) | [`.agents/skills/orchestrator-defensive/SKILL.md`](skills/orchestrator-defensive/SKILL.md) |
| Orchestrator (Greedy) | [`.agents/skills/orchestrator-greedy/SKILL.md`](skills/orchestrator-greedy/SKILL.md) |
| Technical Analyst | [`.agents/skills/technical-analyst/SKILL.md`](skills/technical-analyst/SKILL.md) |
| Volume & Liquidity Analyst | [`.agents/skills/volume-liquidity/SKILL.md`](skills/volume-liquidity/SKILL.md) |
| Liquidation Heatmap Observer (15m & 4h) | [`.agents/skills/liquidation-heatmap-observer/SKILL.md`](skills/liquidation-heatmap-observer/SKILL.md) |

### Coding-Agent Orchestration (Auto vs. `/swarm`)

- **Standing Swarm Default:** Keep Swarm active in this project unless the user explicitly says otherwise.
- **Workstream Slicing:** The coordinator triggers parallel multi-agent execution automatically whenever a task benefits from concurrent workstreams (e.g., independent `data.py`/`liquidation.py`, `agents.py`/`pipeline.py`, `cli.py`, or audit slices); otherwise it uses single-agent or sequential execution per [`.agents/subagents/SUBAGENTS.md`](subagents/SUBAGENTS.md).

- **Execution Mechanism:** Use `invoke_subagent` / `run_workflow` by default, or the `swarm` board tool when `/swarm` is active.
- **Coordinator Authority:** Owns task slicing, locking wire contracts (`btc_cli/agents.py` schemas, `btc_cli/storage.py` records, `.agents/skills/*/SKILL.md`) before fanning out writers, landing edits, updating `.agents/TODO.md`, and running Section 8 gates. Workers never edit `.agents/TODO.md`, `.agents/PROJECT_HISTORY.md`, or run `git commit`/`git push`.
- **Workspace Isolation:** Concurrent writers use `workspace: "share"` with disjoint owned files; read-only auditors/verifiers use `workspace: "inherit"`.
- **Standard Flow:** (1) Assess & slice → (2) Parallel build/audit → (3) Land changes & run Section 8 gates before teardown → (4) Report outcomes and verification steps.

