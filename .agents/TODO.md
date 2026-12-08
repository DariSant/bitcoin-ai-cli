# TODO — Active Execution Queue

Live checklist for the current step (`.agents/AGENTS.md` §4). Completed items stay checked until `/wrap_up`.

## Active Follow-Up — Multi-Day OOS Upper-Tier Completion (`research/oos_study_2026_12/`)

- [x] Review `check-setup` model drift: retired `gemini-3-flash` removed from `tier_2` (2026-12-04). Unassigned but served: `gemini-3.5-flash`, `gemini-3.7-flash` — check their AI Studio limits before adding to a tier.

## Done 2026-12-04 — Strategy 0.4 (branch `test/oracle-paper-study`)

- [x] Strategy 0.4 fixes before the paper study (details in `execution_plan/TESTING_PLAN.md` §6): liquidation-level target bug, target gate, Python-checked targets + `TRADEABLE SIDES`, live-price fields, Volume Profile windows, grounded skill prompts.
- [x] Retry bug (`RuntimeError: No active exception to reraise`), no day-long exhaustion on 5xx, retired `gemini-2.5-flash` removed (`tier_2` is now `gemini-3.6-flash` only).
- [x] Daily model scout (`btc_cli/model_scout.py`, `[model_scout]` in config.toml): the first `run` at least 5 min after the quota reset probes every candidate model, ranks the ones that answer (Flash / Flash-Lite by version; codenames by `top_preference`) and writes `model_roster.json`, which routing uses. Manual: `uv run app.py scout-models`. Report log: `logs/model_scout.jsonl`. First real roster (2026-12-04) added `gemini-3.7-flash` and `gemini-3.5-flash` to `tier_2` (20 → 60 premium RPD).
- [x] `gemini-2.5-pro` stays out of `top_preference`: Google's published limits show no free tier for it, nor for gemini-4-carbon / neon / argon or the 3.x Pro models (2026-12-04).
- [x] Real free-tier limits read from Google (Service Usage API, 2026-12-04): Flash models and hydrogen 20/day and 5/min, Flash-Lite 500/day and 15/min. They match config.toml. The scout reads them daily when `GEMINI_QUOTA_KEY_FILE` is set (`btc_cli/quota_limits.py`).
- [ ] Owner: add `GEMINI_QUOTA_KEY_FILE=C:\Users\dsant\.config\btc-cli\quota-reader.json` to `.env`. On Oracle, copy the key to `/etc/btc-cli/quota-reader.json` (mode 600).

## Active — Forward Paper Trading & Cost Measurement (started 2026-12-04)

- [x] Token usage logged per Gemini call to `logs/token_usage.jsonl` (live + research).
- [x] Local scheduler: `deploy/windows/register_task.cmd` → Task Scheduler `BTC_CLI\paper_run`, every 30 min (only while logged in & awake). Output: `logs/scheduler.log`.
- [ ] After ~1 week: review ledgers (`output_alpha/{greedy,defensive}/`) and the real per-cycle cost from `token_usage.jsonl`.
- [ ] Large OOS replay (~1,000 states, `tier_3_wide` + cache) vs. mechanical baselines on identical states.
- [ ] ~~After midnight `America/Los_Angeles` quota reset, run the resume commands in `research/oos_study_2026_12/README.md` §4 to fill the 47 pending upper-tier Golden bake-off calls (`24` in Replay 1 + `23` in Replay 2), re-render all 3 HTML reports, and append `DONE` lines to `research/oos_study_2026_12/state.jsonl`.~~ Dropped 2026-12-04: 4 Golden states can't answer the model question; replaced by arm M of `execution_plan/TESTING_PLAN.md`.

## Phase 6 — Oracle Cloud Deployment & `1.0` Freeze *(Next)*

- [x] Experiment Layer (`TESTING_PLAN.md` §8 steps 1–4): `[experiment]` in `config.toml`, paired arms `P`/`NL`/`RAW`/`M`/`B` in `btc_cli/experiment.py`, batched idempotent `experiment resolve`, `experiment status`, standalone HTML `experiment report`, and `deploy/windows/run_experiment_resolve.cmd` (verified 2026-12-08, `305 passed`).
- [x] Translated & documented Strategy 0.5 candidate `EST2` (`research/candidates/est2_ema_structure.{pine,md}`); kept out of frozen Strategy 0.4.
- [ ] Schedule daily Windows shadow-trade resolution (`BTC_CLI\experiment_resolve`) and/or run R1/R2 historical replays while waiting for `eu-madrid-1` VM capacity.
- [ ] Provision `eu-madrid-1` ARM64 VM and configure environment (`uv`, `.env`, `BTC_CLI_DATA_DIR`, timezone UTC).
- [x] Add `deploy/linux/` (`setup.sh`, systemd timers `btc-cli-run`, `btc-cli-resolve`, `btc-cli-check`, `btc-cli-backup`, `logrotate-btc-cli`, and `README.md`) with strict LF line endings (`tests/test_deploy_linux.py`).
- [x] Dead-man's-switch heartbeat (`btc_cli/heartbeat.py` + `HEALTHCHECKS_PING_URL`).
- [ ] Optional: add Telegram alerts.
- [ ] Lock `strategy_version = "1.0"` only after the paper study's day-28 decision (`execution_plan/TESTING_PLAN.md`).
