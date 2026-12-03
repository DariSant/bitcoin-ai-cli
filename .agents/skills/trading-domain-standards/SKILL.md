---
name: trading-domain-standards
description: >-
  Engineering and platform standards for Bitcoin AI CLI: Windows/Linux
  cross-platform traps, Google GenAI retries, ccxt futures history quirks,
  Rich markup escaping, test isolation, and time-zone verification.
---

# Trading & Platform Domain Standards

Consolidated engineering lessons and hard-won platform rules for `btc_cli/`, `research/`, and `tests/`.

## 1. Cross-Platform & File Writing (Windows vs. Linux ARM64)

- **Always use `pathlib` and `encoding="utf-8"`** on every `open()`. Build paths from `config.PROJECT_ROOT` / `config.DATA_DIR`, never `os.getcwd()`.
- **Line endings:** `.gitattributes` enforces `* text=auto eol=lf`. When rewriting files from Python scripts on Windows, pass `newline="\n"` or `write_bytes()` so `\n` isn't silently converted to `\r\n`.
- **File locks instead of PID probing:** `os.kill(pid, 0)` sends `CTRL_C_EVENT` on Windows. Use OS file locks (`msvcrt.locking` on Windows, `fcntl.flock` on Linux), never PID probing.
- **Windows venv launcher PID:** Under `uv` on Windows, `subprocess.Popen([sys.executable, ...]).pid` is the launcher PID, not the child interpreter's `os.getpid()`.
- **PowerShell 5.1:** Never use `&&` or `||`; separate commands with `;` and check `$LASTEXITCODE`.
- **Rich bracket escaping:** Titles like `"config.toml [gemini]"` lose `[gemini]` unless escaped (`r"\[gemini]"` or `rich.markup.escape`).

## 2. Config, Paths & Test Isolation

- **Read config attributes at call time:** Always reference `config.BASE_DIR` (never `from btc_cli.config import BASE_DIR`), because test fixtures and runtime helpers rebind attributes on `config`.
- **New path settings:** Any new path constant in `btc_cli/config.py` must also be redirected into `tmp_path` inside `tests/conftest.py`'s `isolated_env` fixture so `real_data_untouched` stays clean.
- **`app.py` import side effects:** `app.py` calls `load_dotenv()` and configures logging on import. Tests must import `app` only after `tests/conftest.py` stubs them. `btc_cli.*` modules have zero import side effects.
- **Timezone checks:** Always use UTC (`datetime.now(timezone.utc)`). Test time-sensitive logic across multiple `TZ` values (`$env:TZ = "EST5"; uv run pytest; Remove-Item Env:TZ`).

## 3. Gemini SDK & Model Rules

- **Retries live in one place (`agents._generate`):** Keep `HttpOptions.retry_options` unset so SDK retries don't multiply against the daily quota. Timeouts arrive as raw `httpx.TransportError`, not `errors.APIError`.
- **429 quota details:** Extract `RetryInfo.retryDelay` and `google.rpc.QuotaFailure` (`quotaId`, `quotaValue`) from `error.details`.
- **Model selection:** Never configure `-latest` aliases, `-preview` models, or experimental codenames for production runs—aliases can swap silently behind the name. Check free-tier RPD in AI Studio (`gemini-3.5-flash-lite` and `gemini-3.1-flash-lite` each provide 500 RPD).

## 4. Exchange & Futures Tick-Data Quirks

- **Never trust `ccxt` `fetch_trades(symbol, since=...)` blindly:** OKX and Bybit ignore `since` in `ccxt` and return latest trades. Binance USDT-M rejects `aggTrades` queries older than 48h (`-4166`).
- **Historical recovery:** For Binance USDT-M ticks older than 48h, use `data.binance.vision` daily archives (published ~07:10 UTC next day). For OKX, use the raw `history-trades` endpoint paged by `tradeId` (paging by timestamp skips boundary-millisecond trades).
- **Candle boundary alignment:** Binance 1m candles can assign boundary-second trades to the next minute (~7% of minutes). Tick checks near level touches should inspect neighbouring minute edges.
- **Pure modules stay pure:** `indicators`, `trade_operator`, `ledger`, and `liquidation` never import `ccxt`, `google`, `os`, `pathlib`, `rich`, `typer`, or `logging` (enforced by `tests/test_architecture.py`).
