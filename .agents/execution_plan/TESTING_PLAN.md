# Testing Plan: paper-trading study on Oracle Cloud before going live

Written 2026-12-04 on branch `test/oracle-paper-study`. For the owner and the coding agents that build it.
Nothing here trades real money. "Live" in this document means live market data, paper trades only.

## 1. Questions the study must answer

| # | Question | Why it matters |
|---|---|---|
| Q1 | Does either AI strategy beat simple rules, after costs? | If not, nothing else matters: the prompts need rework before going live |
| Q2 | Does the Liquidation Heatmap Observer improve decisions? | It costs 1 of every 5 calls, and the 12-state A/B was noise |
| Q3 | Do better models make better decisions? | It decides whether paid billing or the quota router are worth having |
| Q4 | Where do the agents fail (infeasible trades, contradictions, stale reads)? | It tells you what to fix in the next strategy version |

## 2. What the evidence says today

From `research/oos_study_2026_12/` and the first live cycle (2026-12-04 10:33 UTC). The samples are small; these numbers show where to look, not what is true.

- **No directional skill is visible yet.** At a 4-hour horizon, the share of directional calls that pointed the right way was:

  | Technical | Volume | Liquidation | Defensive | Greedy | Base rate (price fell in the next 4h) |
  |---|---|---|---|---|---|
  | 9/21 | 7/21 | 4/11 | 5/14 | 6/22 | 12/24 |

  At 24 hours, the Technical analyst was right 14/21, which is just the base rate of a falling market (16/24 down).
- **The Orchestrator proposes trades the Operator can't take.** These are directional verdicts rejected as `RR_TOO_LOW` even though the Orchestrator receives Python-validated targets:

  | Strategy | 90-day replay | 30-day replay | First live cycle |
  |---|---|---|---|
  | Defensive | 6/14 | 4/7 | – |
  | Greedy | 7/22 | 3/12 | rejected again |

- **Greedy has no selectivity.** It sat out 2 of 24 states (8%), so it trades almost every time. Typical loss is −1.17R, and it won 2 of 15 trades.
- **Premium models have no data.** In the "Golden" bake-off, every premium model call returned `QUOTA_EXHAUSTED` except one. Q3 is entirely open.
- **Some problems are in the data the agents get, not in the models:**
  - The 4h "price" is the last *closed* 4h candle. In the live cycle, the 4h close was 50,590 while the live price was 51,640, so `va_status = BREAKING_BELOW_VAL` was already out of date, and every agent repeated it.
  - The volume profiles span 1,000 candles: about 5.5 months on 4h and about 10 days on 15m. On 4h the POC (point of control, the price with the most traded volume) was 21% away; on 15m it was 13% away. Both are irrelevant for trades held at most 24 hours. The "magnet" then defaults to a nearby VAL (value area low), which gives a poor risk/reward and a rejection.
- **The agents write a lot of narrative.** Phrases like "institutional capital flow" and "liquidity void" don't come from any input. Some labels contradict each other (`REJECTION` + `BREAKOUT_DISCOVERY`). Greedy rated threat proximity `LOW` with resistance 1.9% away and a squeeze cluster 0.67% overhead.
- **What works well:**
  - Replies follow the schema 100% of the time, and magnet targets parse 100%.
  - The numbers agents quote match their inputs.
  - The Python Operator is a reliable guardrail.
  - Defensive uses liquidation risk sensibly (SYN-005, and today's sit-out).

## 3. Design: paired arms on the same cycles, scored later

Running arms one after another (week 1 on configuration A, week 2 on B) would mix up the effect of the arm with the effect of the market regime. Instead, **every arm decides on the same cycle from the same data**. Decisions are recorded as *shadow trades* and scored later against real 1-minute and tick data, using the resolver in `btc_cli/ledger.py`.

Shadow trades are independent of open positions. A position no longer blocks a cycle, so every cycle that passes the Activity Gate gives one sample per arm. That is about **38 cycles a day** (79% gate pass rate × 48 slots).

### Arms (both strategies in every arm)

| Arm | What changes | Extra calls per gated cycle | Answers |
|---|---|---|---|
| **P** (control) | Today's pipeline with liquidation, **every call pinned to `gemini-3.5-flash-lite`** | 3 analysts + 2 Orchestrators | baseline |
| **NL** (no liquidation) | Same Technical and Volume reports, Orchestrator sees no liquidation report | 2 | Q2 |
| **RAW** (raw liquidation data) | Liquidation numbers passed straight to the Orchestrator, without the LLM observer | 2 | Q2: is the *agent* needed, or only the data? |
| **M** (premium models) | Same 3 reports, Orchestrator on `gemini-4-hydrogen` or `gemini-3.8-flash` | budgeted: 20 + 20 a day, spread over 24h | Q3 |
| **B** (baselines, no AI) | 4h trend-follow (EMA 34/89/144 alignment), `ema_cross`, seeded random, analyst-consensus (trade when Technical and Volume agree, no Orchestrator) | 0 | Q1 |

- Every directional decision goes through the same Python Operator (stops, R:R, costs, sizing), so the arms differ only in their verdicts.
- **Quota on one free key, per day:** about 38 × 9 = 342 Flash-Lite calls (limit 1,000) + 40 premium calls (limit 80). That leaves about 600 Flash-Lite calls for the historical replay (§4).
- **The daily model scout** (`btc_cli/model_scout.py`) changes which models production routing uses from day to day. Study arms therefore name their models explicitly and never read the scout's roster; it only steers the normal paper ledger, and later live trading.
- **Why arm P is pinned to Flash-Lite:** today the router uses premium models at peak hours. That would mix model quality with time of day. Pinning P keeps the control clean, and all premium quota goes to arm M.
- **The paper ledger stays as it is.** One position per strategy, using arm P's verdicts. It is the realistic "what would the account have done" view.
- **A measurement that needs no trade outcomes (Q3):** how often arm M's verdict differs from arm P's on the same reports. A verdict can only change P&L where they differ. If they agree on 90%+ of cycles, models can't matter much, and you'll know that within a week.

### Recorded on every cycle

- Raw inputs, including the liquidation map. Binance only serves about 30 days of liquidation history, so recording it now builds the long liquidation dataset that future replays need.
- Every arm's verdict and its Operator ticket or rejection.
- Tokens and latency, from `logs/token_usage.jsonl`.

## 4. Historical replay (runs alongside, gives regime variety)

One live month covers one or two market regimes. The replay adds a range of regimes now, using `research/eval_models.py` with the cache and Flash-Lite only:

- **R1:** 90 days, about 500 states, no liquidation, both strategies + the baselines from §3.
- **R2:** the last 30 days, about 300 states, with and without liquidation, paired.
- Budget: at most 550 calls a day, so it fits next to the live study. It takes about 4–5 days.
- **Drop** the 47 pending "Golden" premium-model calls: 4 states can't answer Q3. Arm M replaces them.

## 5. Duration and checkpoints

One week is enough for the measurements that don't depend on P&L (agreement between arms, rejection rates, failures). It is not enough to judge P&L. Consecutive 30-minute decisions overlap in the same price moves, so 38 cycles a day are worth far fewer independent samples.

| When | What we can conclude |
|---|---|
| **Day 3** | Plumbing works: every arm records every gated cycle, the resolver closes shadow trades, quota fits, no crashes |
| **Day 7** | Q3 first read (how often arm M differs from arm P). Q4 (rejection rates, contradictions). Q1/Q2 trends only |
| **Day 14** | First P&L read with confidence intervals (about 260 decisions per arm) + replay R1/R2 results |
| **Day 28** | **Decision point.** About 530 decisions per arm; Q1, Q2 and Q3 answered as far as the data allows |

### Statistics

- Primary metric: **mean net R per directional decision**.
- Arms are compared as paired differences on the same cycles. 95% intervals come from a block bootstrap by day, to account for overlapping trades.
- Secondary metrics: 4-hour directional hit rate, sit-out rate, `RR_TOO_LOW` rate, verdict changes between arms, schema failures, tokens per decision.

### Decision rules, fixed now before seeing results

- **Q1:** an AI strategy is "worth continuing" only if its mean net R beats the 4h trend-follow baseline and the lower end of its 95% interval is above −0.05R. Otherwise, rework the prompts and inputs (§6) as a new `strategy_version`, and run the study again.
- **Q2:**
  - Keep the liquidation agent if arm P beats both NL and RAW by ≥ +0.05R.
  - If RAW ≈ P, drop the agent and pass the raw numbers. That saves 1 of every 5 calls.
  - If NL ≥ P, drop liquidation entirely.
- **Q3:**
  - If arm M agrees with arm P on ≥ 85% of verdicts and its paired ΔR is not positive, stay on Flash-Lite and simplify the quota router.
  - If ΔR ≥ +0.1R, consider paid billing. The measured cost is about $0.02 per cycle on Hydrogen, roughly $28 a month.

## 6. Strategy 0.4 (fixed before the study), then freeze

Done on 2026-12-04 with the owner's approval, so the study measures a setup without the known faults:

1. **Liquidation levels as targets:** `candidate_targets` read `price_center`, but `liquidation.py` writes `price`, so no liquidation level was ever a target. This also means the v0.3 liquidation A/B only changed the agent's text, never the targets.
2. **Target gate:** if no target on either side clears net R:R, the cycle stops before any Gemini call (`NO_FEASIBLE_TARGET`). On 300 states from the 90-day data, 93% pass the gate.
3. **Python-checked targets:** the Operator trades the closest valid candidate on the chosen side, no longer the Volume analyst's free-text magnet. The Orchestrator prompt lists `TRADEABLE SIDES`; a verdict for a blocked side is rejected as `NO_VALID_TARGET_FOR_SIDE`.
4. **Live price:** `price`, `va_status` and the distance fields use the live price; indicators stay on closed candles (`indicators.with_live_price`).
5. **Volume Profile windows:** 7 days on 15m, 30 days on 4h (`[indicators] vp_lookback_*`).
6. **Grounded prompts:** cite only input fields, no invented participants or flows, risk labels must agree with the reported distances.
7. **Not strategy changes, found the same day:**
   - A retry bug hid 5xx errors as `RuntimeError`.
   - A temporary 5xx no longer rules a model out for the whole day; only a 429 or 404 does.
   - `gemini-2.5-flash` (404 for new users) was removed from `tier_2`.

From the study's day 0, nothing that affects decisions changes for 28 days. Records carry `strategy_version = "0.4"` and `experiment_id = "oracle-2026-12"`.

Candidates for v0.5, judged on study data rather than intuition:

- Greedy's sit-out rate.
- Whether the liquidation agent stays (Q2).
- Whether to pin models (Q3).
- Skipping no-target states in the historical replay, to save calls; v0.4 rejects them, so the results are the same.

## 7. Oracle deployment (the server stays on for later live use)

- **What the owner does:**
  - Create an Oracle Cloud account and an Always Free VM (Ampere A1, Ubuntu 24.04, `eu-madrid-1`).
  - Add an SSH key.
  - Create a healthchecks.io check. Telegram is optional.
- **What the coding agent builds** (`deploy/linux/`):
  - `setup.sh`: installs `uv`, clones the repo at the branch, runs `uv sync --locked` and `uv run pytest`, creates `/etc/btc-cli/env` (mode 600) and sets `BTC_CLI_DATA_DIR=/var/lib/btc-cli`. If the quota-reader key is copied to `/etc/btc-cli/quota-reader.json` (mode 600), the env file also sets `GEMINI_QUOTA_KEY_FILE` so the daily scout uses Google's published limits.
  - systemd timers:
    - `btc-cli-run.timer`: `OnCalendar=*:0/30:30`, UTC, oneshot. The healthchecks ping goes in this service.
    - `btc-cli-resolve.timer`: daily, scores shadow trades.
    - `btc-cli-check.timer`: daily `check-setup`.
    - `btc-cli-backup.timer`: nightly tarball of the data folder, keeping 14 days.
  - logrotate for `logs/`.
  - `app.py experiment report`: writes an HTML summary per checkpoint. Copy it to your PC with `scp`.
- **On the day Oracle starts running:** disable the Windows task (`schtasks /change /tn "BTC_CLI\paper_run" /disable`). Two machines on one key would double quota use and duplicate the paper ledger.
- **Later move to real-money trading:** the same VM and timers, with the paper Operator swapped for an execution module. That is a separate plan, written after the day-28 decision.

## 8. Build order (on `test/oracle-paper-study`)

1. **Experiment layer:**
   - A `[experiment]` config section: `enabled`, `experiment_id`, arms, the pinned control model and the arm M budget.
   - `btc_cli/experiment.py`: runs the arms after analytics and records shadow trades to `output_alpha/experiment/`.
   - Analytics run on every gated cycle while the experiment is on, even when a paper position is open.
   - Tests use fake Gemini only. A test asserts exactly 9 Flash-Lite calls per gated cycle, plus arm M when budgeted.
2. **Baselines arm B:** pure Python. Reuses `research/backtest_rules.py` rules where possible.
3. **Shadow resolver:** `app.py experiment resolve`, using `ledger.resolve_trade` on fetched 1-minute and tick data. Idempotent.
4. **Report:** `app.py experiment report`: paired ΔR with block-bootstrap intervals, agreement rates, rejection rates, tokens.
5. **Oracle deploy files** (§7). The owner provisions; the agent writes the scripts and checks them on the VM.
6. Start the replays R1 and R2 (§4).
7. Day 0: start the study, then follow the checkpoints in §5.
