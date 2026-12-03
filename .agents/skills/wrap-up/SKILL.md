---
name: wrap-up
description: >-
  Workflow skill for /wrap_up. Appends a concise milestone summary to
  PROJECT_HISTORY.md, cleans completed items from TODO.md, verifies zero
  secret leaks via git status, and proposes a commit.
---

# `/wrap_up` Protocol

Execute this exact sequence when the user triggers `/wrap_up` (per [`.agents/AGENTS.md`](../../AGENTS.md) §5):

1. **Update Project History:** Append a concise dated entry (newest first) to [`.agents/PROJECT_HISTORY.md`](../../PROJECT_HISTORY.md) summarizing completed plan steps, key owner decisions, verification status, and the next phase/step.
2. **Clean Live TODO:** Update [`.agents/TODO.md`](../../TODO.md) by deleting all completed (`[x]`) tasks and queuing the next step's tasks from [`.agents/execution_plan/SUMMARY.md`](../../execution_plan/SUMMARY.md) / [`.agents/execution_plan/EXECUTION_PLAN.md`](../../execution_plan/EXECUTION_PLAN.md).
3. **Security & Git State Check:** Run `git status`, `git diff --stat`, and `git branch -vv` to confirm zero `.env`, secret, or `output_alpha/`/`output_beta/` leaks and summarize the current Git state (uncommitted changes, current branch, commits ahead of `origin`, merged branches).
4. **Git Disposition & Rule Review:**
   - Explicitly ask the user what to do with the Git state: **leave unchanged**, **commit**, **merge**, **push**, and/or **delete merged branches** (proposing exact commands where helpful; never commit, merge, push, or delete branches without explicit user approval).
   - Ask whether any newly discovered project norm should be added concisely to [`.agents/AGENTS.md`](../../AGENTS.md).
