# Out-of-Sample Real BTC/USDT:USDT Replay & 30-Day Liquidation A/B Study (2026-12)

Self-contained archive and multi-day handoff pack for the Out-of-Sample (OOS) historical evaluation of `strategy_version = "0.3"` on **real public Binance USDT-M Perpetual Futures (`BTC/USDT:USDT`)** market data.

> **For the next agent picking this up:** Read this file and `state.jsonl` first. All `tier_3_wide` live evaluations and the 30-day A/B comparison are **already complete and cached** in `research/eval_cache/` (Git-ignored). Only **47 upper-tier Golden bake-off calls** (`24` in Replay 1 + `23` in Replay 2) remain pending after midnight `America/Los_Angeles` quota reset. Re-running the resume commands below will reuse 100% of cached responses and only spend quota on the pending upper-tier cells.

---

## 1. Study Status

Append-only progress log: [`state.jsonl`](./state.jsonl)

| Step | Status | Live Calls Used | Cache Hits | Pending Quota Calls | Primary Artifacts |
|---|---|---:|---:|---:|---|
| `fetch_dataset` | `DONE` | 0 | 0 | 0 | `synthetic_data/output/real_oos_90d/` *(Git-ignored)* |
| `layer1_backtests` | `DONE` | 0 | 0 | 0 | [`oos_90d_backtest.json`](./oos_90d_backtest.json), [`oos_30d_backtest.json`](./oos_30d_backtest.json) |
| `replay1_90d_noliq` | `DONE_WITH_PENDING_UPPER_TIERS` | 60 | 36 | **24** | [`oos_90d_noliq_eval.json`](./oos_90d_noliq_eval.json), [`oos_90d_noliq_report.html`](./oos_90d_noliq_report.html) |
| `replay2_30d_liq` | `DONE_WITH_PENDING_UPPER_TIERS` | 37 | 24 | **23** | [`oos_30d_liq_eval.json`](./oos_30d_liq_eval.json), [`oos_30d_liq_report.html`](./oos_30d_liq_report.html) |
| `ab_comparison_30d` | `DONE` | 0 | 0 | 0 | [`oos_30d_ab_comparison.json`](./oos_30d_ab_comparison.json), [`oos_30d_ab_comparison.html`](./oos_30d_ab_comparison.html) |

---

## 2. Dataset Provenance

- **Location:** `synthetic_data/output/real_oos_90d/` *(Git-ignored; regenerate if missing via `uv run python research/fetch_history_dataset.py --days 90 --out synthetic_data/output/real_oos_90d`)*
- **Source:** Public Binance `binanceusdm` (`BTC/USDT:USDT`) OHLCV, 8h funding history, and `/futures/data/{openInterestHist,topLongShortPositionRatio,takerlongshortRatio}` ($0 API cost, zero look-ahead).
- **OHLCV Window:** `129,599` real `1m` bars (`2026-09-04T20:07:00Z` .. `2026-12-03T20:05:00Z`).
- **Real Liquidation Window (`REAL_BINANCE_FAPI`):** `2,783` `15m` bars + `173` `4h` bars (`2026-11-04T20:15:00Z` .. `2026-12-03T19:45:00Z`, Binance's ~30-day public history ceiling).
- **LLM Response Cache:** `research/eval_cache/` *(Git-ignored, persistent across days; keyed by SHA-256 of prompt + model + schema)*.

---

## 3. Quantitative Summary (`tier_3_wide`, Live Gemini)

### A. Layer 1 Mechanical Baselines & Real Activity Gate (0 LLM calls)
- **Real Activity Gate (90d):** Skipped **`21.03%`** of 30m cycles (`629 / 2,991` skipped; `2,362` active), confirming the `0.5` RVOL / `0.15%` / `0.60%` thresholds filter dead market periods effectively.
- **90-day mechanical expectancy (net bearish BTC tape):**
  - `always_long`: `-0.484R` (`-$5,310`) | `always_short`: `+0.091R` (`+$1,098`) | `ema_cross`: `-0.364R` (`-$3,749`) | `seeded_random`: `-0.307R` (`-$3,701`) — `4/4 PASS`.
- **30-day tail mechanical expectancy:**
  - `always_long`: `-0.590R` (`-$3,925`) | `always_short`: `+0.264R` (`+$1,712`) | `ema_cross`: `-0.230R` (`-$1,382`) | `seeded_random`: `-0.233R` (`-$1,698`) — `4/4 PASS`.

### B. Replay 1 — 90-Day OOS Without Liquidation (`24` states: `12` recent 28d + `12` earlier)
- **Execution Solidity:** **`100.0%`** schema compliance, **`100.0%`** `magnet_target` parse rate.
- **Defensive:** `41.7%` SIT (`10/24`), `8` opened (`1W / 5L / 2 TIME_EXIT`), `16.7%` WR, `-0.290R` avg (`-2.324R` total). Rejections: `RR_TOO_LOW: 5`, `INVALID_DIRECTION: 1`.
- **Greedy:** `8.3%` SIT (`2/24`), `15` opened (`2W / 11L / 2 TIME_EXIT`), `15.4%` WR, `-0.487R` avg (`-7.305R` total). Rejections: `RR_TOO_LOW: 7`.

### C. Independent 30-Day Liquidation A/B (`12` exact paired timestamps: `2026-11-06T08:00Z` .. `2026-12-02T00:00Z`)
Both arms used **identical** Tech & Volume subagent outputs (`24/24` cache hits reused); the **only** variable changed was enabling the real Binance `Liquidation Heatmap Observer`.

| Strategy | Arm | SIT % | Opened | W / L / TE | Win Rate | Avg R | Total R | Δ Total R | Flips |
|---|---|---:|---:|---|---:|---:|---:|---:|---|
| **Defensive** | Without Liq | 25.0% | 5 | 1 / 2 / 2 | 33.3% | `+0.261R` | `+1.307R` | — | — |
| **Defensive** | With Real Liq | 41.7% | 3 | 1 / 1 / 1 | 50.0% | `+0.619R` | `+1.857R` | **`+0.550R`** | `2 / 12` (`16.7%`) |
| **Greedy** | Without Liq | 8.3% | 8 | 2 / 4 / 2 | 33.3% | `+0.148R` | `+1.186R` | — | — |
| **Greedy** | With Real Liq | 0.0% | 9 | 2 / 5 / 2 | 28.6% | `+0.008R` | `+0.073R` | **`-1.113R`** | `1 / 12` (`8.3%`) |

**Verdict-Flip Attribution:**
1. **`SYN-005` (`2026-11-13T12:00Z`, `uptrend`, Defensive) — HELPED (`+1.173R`):** Flipped `GO SHORT → SIT ON HANDS` because `15m` heatmap flagged a dense short-squeeze cluster just `+0.405%` overhead (`69,570.84`). Avoided a `-1.173R` stop-out.
2. **`SYN-010` (`2026-11-27T20:00Z`, `high_vol_spike`, Defensive) — HURT (`-0.624R`):** Flipped `GO SHORT → SIT ON HANDS` due to immediate `15m` downside long-cluster friction at `59,346.48`. Missed a `+0.624R` winning trade.
3. **`SYN-009` (`2026-11-23T22:00Z`, `chop_range`, Greedy) — HURT (`-1.113R`):** Flipped `SIT ON HANDS → GO LONG` attempting to fade a downside long-liquidation cluster (`61,155.25`) against a bearish 4H trend; stopped out for `-1.113R`.

---

## 4. Resume Commands (After Midnight `America/Los_Angeles` Quota Reset)

Run these from the repo root (`c:\Users\dsant\Desktop\Bitcoin_CLI_Repo`) in Windows PowerShell to complete the **47 pending upper-tier Golden bake-off calls** (`tier_0`, `tier_1`, `tier_2`) and refresh all 3 HTML reports. All `tier_3_wide` calls will hit `research/eval_cache/` at **0 API cost**.

```powershell
# 1. Resume Replay 1 (fills 24 pending upper-tier Golden calls; 0 wasted tier_3 calls)
uv run python research/eval_models.py `
  --dataset synthetic_data/output/real_oos_90d `
  --live --no-liquidation `
  --count 24 --split-recent-days 28 --golden 4 `
  --out research/oos_study_2026_12/oos_90d_noliq_eval.json

# 2. Resume Replay 2 (fills 23 pending upper-tier Golden calls on exact same 12 timestamps)
uv run python research/eval_models.py `
  --dataset synthetic_data/output/real_oos_90d `
  --live --only-last-days 28 `
  --timestamps-from research/oos_study_2026_12/oos_90d_noliq_eval.json `
  --golden 4 `
  --out research/oos_study_2026_12/oos_30d_liq_eval.json

# 3. Re-render Replay 1 & Replay 2 HTML reports
uv run python research/render_report.py `
  --backtest research/oos_study_2026_12/oos_90d_backtest.json `
  --eval research/oos_study_2026_12/oos_90d_noliq_eval.json `
  --out research/oos_study_2026_12/oos_90d_noliq_report.html

uv run python research/render_report.py `
  --backtest research/oos_study_2026_12/oos_30d_backtest.json `
  --eval research/oos_study_2026_12/oos_30d_liq_eval.json `
  --out research/oos_study_2026_12/oos_30d_liq_report.html

# 4. Recompute & re-render Independent 30-Day A/B Comparison (0 API calls)
uv run python -c "import json; from pathlib import Path; from research.eval_models import build_ab_comparison; ab = build_ab_comparison(json.loads(Path('research/oos_study_2026_12/oos_90d_noliq_eval.json').read_text(encoding='utf-8')), json.loads(Path('research/oos_study_2026_12/oos_30d_liq_eval.json').read_text(encoding='utf-8'))); Path('research/oos_study_2026_12/oos_30d_ab_comparison.json').write_text(json.dumps(ab, indent=2), encoding='utf-8')"

uv run python research/render_report.py `
  --mode ab `
  --ab-json research/oos_study_2026_12/oos_30d_ab_comparison.json `
  --out research/oos_study_2026_12/oos_30d_ab_comparison.html
```

After running, append updated `DONE` entries to `research/oos_study_2026_12/state.jsonl` (never overwrite previous lines) and update Section 1 of this `README.md`.

> **Model Config Note (`check-setup`):** `gemini-3-flash` in `config.toml` (`tier_2`) is no longer served by Google's API. Before running the upper-tier Golden bake-off, consider replacing `gemini-3-flash` with an active model (e.g., `gemini-3.7-flash` or `gemini-2.5-flash`) and confirming via `uv run app.py check-setup`.
