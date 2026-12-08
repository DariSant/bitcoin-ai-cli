# EST2 ("Estructura 2 EMA") — Strategy 0.5 Candidate Analysis

English translation stored verbatim in [`est2_ema_structure.pine`](est2_ema_structure.pine).

## 1. What `EST2` Measures

`EST2` is a volatility-normalized EMA structure oscillator (written for 1m bars, `EMA 13` vs. `EMA 34`, `ATR 14`), measuring both **trend expansion/compression** and **trend health** in ATR units:

| Metric | Formula | Meaning |
| --- | --- | --- |
| **Normalized Spread (`sep`)** | `(EMA_13 - EMA_34) / ATR_14` | Signed trend separation in ATR units (comparable across volatility regimes). |
| **Signal (`sig`)** | `EMA_8(sep)` | Momentum trigger (`sep > sig` vs. `sep < sig` measures whether spread is expanding or fading). |
| **Fast / Slow Slopes (`pF`, `pS`)** | `(EMA[0] - EMA[5]) / ATR_14` | 5-bar rate of change of each EMA normalized by ATR; deadzoned at `±0.10 ATR` (`flat`). |
| **Slope State (`state`)** | `2` (healthy), `1` (pullback), `0` (deterioration) | `2`: slow & fast EMA slopes both agree with `sign(sep)`; `1`: slow slope still agrees (`dS == dir`) while fast pauses/retraces (`dF != dir`); `0`: slow slope no longer supports the direction (`dS != dir`). |
| **Dynamic Regimes (`comp`, `ext`)** | Rolling `1000`-bar `|sep|` quantiles (`P20` / `P95`) | `comp = 1` when `|sep| < P20` (coil/compression before breakout); `ext = 1` when `|sep| > P95` (overextended stretch / mean-reversion risk). |

## 2. Comparison Against Current `btc_cli/indicators.py`

In Strategy `0.4` (`btc_cli/indicators.py`), the Technical Analyst currently receives **static raw levels** on `4h` and `15m`:
- `price`, `ema_34`, `ema_89`, `ema_144`, `dist_144_percent`, `rsi_13`, `rsi_47`, `rsi_delta`, `calculated_support`, `calculated_resistance`, `atr_14`.
- There is **no** ATR-normalized EMA spread (`(ema_34 - ema_89) / atr_14` or `(ema_13 - ema_34) / atr_14`), **no** EMA slope/velocity (`pF`, `pS`), and **no** historical compression/overextension percentile flags (`comp`, `ext`).

### Potential Value Added

1. **Pullback vs. Trend Death (`state = 1` vs `0`):** Today's Technical Analyst prompt asks for `ALIGNMENT`/`CONFLICT` from snapshots only; it cannot distinguish a healthy pullback (`dS == dir`, `dF != dir`) from a rolling-over trend (`dS != dir`) without multi-bar slopes.
2. **Overextension & Breakout Filtering (`ext`, `comp`):** Detecting `|sep| > P95` explicitly warns Orchestrators against chasing late trends (`REJECTION` / exhaustion), while `comp` flags coiled regimes (`EMAs converged`) before expansion.
3. **Zero AI Cost:** Pure Python math (`pandas_ta` + `numpy`), deterministic, and trivially added alongside `extract_tech_data` — or tested first as a mechanical baseline in `research/`.

### Caveats / Tuning Needed for `btc_cli`

- The Pine script's defaults (`EMA 13/34` on `1m`) reflect sub-hour scalping; for our `15m` / `4h` horizon (max hold `24h`), it would need evaluation on `15m` (`EMA 13/34` or `EMA 34/89`) and `4h`.
- `1000` bars fits cleanly inside our existing `[market] analysis_candles = 1000` fetch with zero extra API calls!

## 3. Why Not Active Today (Strategy 0.4 Freeze)

Per `.agents/execution_plan/TESTING_PLAN.md` §6, `strategy_version = "0.4"` is **frozen** for the 28-day paired study so Q1/Q2/Q3 remain unconfounded. Adding `EST2` fields to subagent inputs or prompts now would alter `0.4` decisions.

### Safe Next Steps
1. **Zero-cost offline test now:** Backtest an `EST2` rule (`state == 2` + exit-from-compression on `15m`/`4h`) in `research/backtest_rules.py` on existing `90d`/`30d` OOS datasets (0 Gemini calls).
2. **Strategy `0.5` promotion:** If the day-28 study shows AI/technical structure needs sharper trend-health inputs, add `EST2` metrics (`ema_sep_atr`, `ema_slope_state`, `ema_sep_pctile`) to `btc_cli/indicators.py` and the Technical Analyst schema/prompt as `strategy_version = "0.5"`.
