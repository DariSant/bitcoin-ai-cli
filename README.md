# Bitcoin AI CLI Tool

An autonomous command-line research and paper-trading engine that pulls live Bitcoin market & derivatives data from Binance (`BTC/USDT:USDT`), runs **3 specialized AI Subagents** + an **Orchestrator** (Defensive and Greedy A/B strategies), and executes deterministic Python risk math for **paper trades**. No real money is ever used.

> **Not financial advice.** This is a learning and research project. It reads public market data only and never places real exchange orders.

---

## How It Works

Each autonomous `run` cycle moves through five stages:

```
 Binance Futures + $0 Liq Model       3 Gemini Subagents              Orchestrator (Def & Greedy)         Pure Python Operator
┌──────────────────────────────┐   ┌───────────────────────────┐   ┌───────────────────────────────┐   ┌────────────────────────────┐
│ 4H + 15m closed OHLCV        │──▶│ 1. Technical Analyst      │──▶│ Synthesizes all 3 reports     │──▶│ Stop loss, target, R:R,    │
│ + OI / L-S / Taker / Funding │   │ 2. Volume & Liquidity     │   │ via 4-Tier Daily Quota Chart  │   │ size, single paper ledger  │
│ -> 15m & 4h Liq Clusters     │   │ 3. Liquidation Observer   │   │ (Peak: 12:00-22:00 Paris)     │   │ + last_run.json heartbeat  │
└──────────────────────────────┘   └───────────────────────────┘   └───────────────────────────────┘   └────────────────────────────┘
```

1. **Open-Trade Resolution:** Checks any active position against closed 15m futures candles and moves hit trades to history.
2. **Market & Liquidation Data Engine:** Fetches closed `4h` and `15m` candles, technical/volume-profile metrics, live ticker price, and public futures Open Interest / Long-Short / Taker / Funding data to compute the closest unswept liquidation pools above and below price on both `15m` and `4h`.
3. **3 Subagents + Orchestrator (Skill-Driven):** Runtime prompts live in `.agents/skills/*/SKILL.md` and return strict schema-validated JSON. A deterministic 4-tier Daily Organizational Chart (`tier_0` → `tier_1` → `tier_2` → `tier_3_wide`, reset at midnight `America/Los_Angeles`) assigns peak-hour models (`12:00–22:00 Europe/Paris`) while keeping a high-RPD Flash-Lite wide fallback.
4. **Python Operator:** Computes entry, volatility-floored stop loss, R:R, and position size in pure Python, writing to one ledger and history per strategy (`output_alpha/<strategy>/`) tagged with `models_used`.
5. **Read-Only Telemetry CLI:** `status`, `history`, and `last` inspect `last_run.json`, ledgers, histories, and `latest.json` offline with zero network or Gemini calls.

---

## Requirements

- **Python 3.13+**
- **[uv](https://docs.astral.sh/uv/)**
- A free **Google Gemini API key** ([Google AI Studio](https://aistudio.google.com/app/apikey)) placed in `.env` (`GEMINI_API_KEY=...`)

---

## Installation

**Linux / macOS:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
cd Bitcoin_CLI_Repo
uv sync
```

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
cd path\to\Bitcoin_CLI_Repo
uv sync
```

Create `.env` in the project root (Git-ignored):

```text
GEMINI_API_KEY=paste_your_key_here
```

Optional: let the daily model scout read Google's own free-tier limit for each model. This needs a
read-only service-account key on the Google Cloud project behind your API key; setup steps are in
`research/probe_cloud_quotas.md`. Keep the key file outside the repo and add its path:

```text
GEMINI_QUOTA_KEY_FILE=C:\Users\you\.config\btc-cli\quota-reader.json
```

Verify installation offline:

```bash
uv run app.py --help
```

---

## Commands

Every command starts with `uv run app.py`.

| Command | Mode | What it does | Options |
|---|---|---|---|
| `run` | Autonomous / On-demand | Executes one full cycle (resolve open trades → 3 subagents → Orchestrator → Operator → `last_run.json`). Takes `run.lock`. | `[SYMBOL]` `--def` `--greed` |
| `status` | **Read-only (offline)** | Shows time since last check, active open trades, alerts, quota window, and **Today / Month / Year / Historic P&L** (`$` and `R`). | `[SYMBOL]` |
| `history` | **Read-only (offline)** | Displays recent closed paper trades newest first. | `[SYMBOL]` `--def` `--greed` `--limit N` |
| `last` | **Read-only (offline)** | Displays the latest saved Orchestrator synthesis and 3 Subagent reports. | `--def` `--greed` |
| `check-setup` | Gemini listing only | Verifies all 4 tiers in `config.toml`, flags retired or newly available text models, and warns on stale quota checks. | none |
| `mock` | **Offline math check** | Sends a payload from `mock_json/` directly to the Python Operator. | `FILENAME` |

**Exit codes:** `0` success · `1` error (AI unreachable/invalid, damaged ledger/history, missing model) · `2` invalid CLI usage · `3` another `run` already holds `run.lock`.

### Examples

```bash
# View read-only dashboard (0 network, 0 Gemini calls)
uv run app.py status

# View closed trades & latest AI reports
uv run app.py history --limit 10
uv run app.py last --def

# Trigger one autonomous cycle (or schedule via systemd every 30m)
uv run app.py run

# Test Operator math offline
uv run app.py mock mock_long.json
uv run app.py mock mock_short.json

# Verify Gemini tiers and quota config
uv run app.py check-setup
```

For scratch runs without touching real data:

```powershell
$env:BTC_CLI_DATA_DIR = "$env:TEMP\btc-cli-dev"; uv run app.py status; Remove-Item Env:BTC_CLI_DATA_DIR
```

```bash
BTC_CLI_DATA_DIR=/tmp/btc-cli-dev uv run app.py status
```

---

## Data Layout

```text
output_alpha/
├── analyze/<strategy>/<YYYY-MM>/             # Timestamped schema v2 analyses
├── analyze/<strategy>/latest.json            # O(1) pointer for `last`
├── operate/<strategy>/<YYYY-MM>/             # Execution footprints
├── <strategy>/<SYMBOL>_paper_ledger.json     # Active OPEN paper trade
├── <strategy>/<SYMBOL>_trade_history.json    # Closed trades (WIN/LOSS)
├── decisions.jsonl                           # Structured verdict & rejection log
└── operator_errors.log                       # Rejected ticket diagnostics
last_run.json                                 # Heartbeat written by `run`
quota_state.json                              # 4-tier Daily Organizational Chart state
logs/system_health.log                        # Model cascade / failure events
error.log                                     # Technical error details
```

---

## Testing

Tests run **100% offline** in temporary directories (`tmp_path`) with mocked exchange and Gemini clients:

```bash
uv run pytest
```

---

## Project Files

| File / Folder | Purpose |
|---|---|
| `app.py` | Thin CLI entry point (loads `.env`, configures logging, starts Typer app) |
| `config.toml` | Market, `[gemini_tiers]`, `[gemini_routing]`, `[gemini_model_limits]`, indicator, and Operator settings |
| `btc_cli/` | Core package (`cli.py`, `pipeline.py`, `agents.py`, `quota_router.py`, `data.py`, `indicators.py`, `liquidation.py`, `trade_operator.py`, `ledger.py`, `report.py`, `storage.py`, `console.py`, `config.py`, `logging_setup.py`) |
| `.agents/` | Governance (`AGENTS.md`, `PROJECT_HISTORY.md`, `TODO.md`), `execution_plan/`, `subagents/`, and runtime agent `skills/*/SKILL.md` |
| `tests/` | Offline `pytest` suite covering pure math, quota chart, liquidation model, `run` cycle, and read-only info CLI |
| `research/` | `$0` public-data feasibility studies (`liquidation_heatmap_study.py`, `activity_gate_study.py`, `tick_data_study.py`) |
| `synthetic_data/` | Planned offline scenario & block-bootstrap rule validation harness |
| `mock_json/` | Sample payloads for `mock` |
