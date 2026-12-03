# TODO — Active Execution Queue

Live checklist for the current step (`.agents/AGENTS.md` §4). Completed items stay checked until `/wrap_up`.

## Active Follow-Up — Multi-Day OOS Upper-Tier Completion (`research/oos_study_2026_12/`)

- [ ] Review `check-setup` model drift (`gemini-3-flash` in `config.toml` `tier_2` is retired; decide replacement model before running Golden bake-off).
- [ ] After midnight `America/Los_Angeles` quota reset, run the resume commands in `research/oos_study_2026_12/README.md` §4 to fill the 47 pending upper-tier Golden bake-off calls (`24` in Replay 1 + `23` in Replay 2), re-render all 3 HTML reports, and append `DONE` lines to `research/oos_study_2026_12/state.jsonl`.

## Phase 6 — Oracle Cloud Deployment & `1.0` Freeze *(Next)*

- [ ] Provision `eu-madrid-1` ARM64 VM and configure environment (`uv`, `.env`, `BTC_CLI_DATA_DIR`, timezone UTC).
- [ ] Add `deploy/` systemd service & 30-minute timer units (`btc-cli-run.service`, `btc-cli-run.timer`) plus log rotation.
- [ ] Add Telegram alerts and dead-man's-switch heartbeat (e.g., Healthchecks.io).
- [ ] Lock `strategy_version = "1.0"` and merge `refactor/v2-autonomous-agents` to `main` after final verification.
