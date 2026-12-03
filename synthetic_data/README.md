# Synthetic Market Data

Reproducible BTC/USDT:USDT perpetual market data, scenario fixtures, and statistical validation for offline rule & model viability testing.

## Rules

- Output never goes into `output_alpha/` or `output_beta/`, and synthetic results are never mixed into live paper-trading performance.
- Datasets are deterministic (`seed` + parameter file + `mtime=0` gzip produce byte-identical outputs).
- Multi-year generated runs live in Git-ignored `synthetic_data/output/`; committed test scenarios live in `synthetic_data/scenarios/`.
- Live Gemini evaluation scripts never run inside `pytest` and require explicit `--mode live`.

## Commands

```powershell
# Rebuild the 6 committed resolution & gate test scenarios
uv run python -m synthetic_data.make_scenarios

# Generate a 60-day calibrated dataset (Git-ignored output/)
uv run python -m synthetic_data.generate --mode calibrated --days 60 --seed 42 --out synthetic_data/output/preview_60d

# Validate synthetic statistics against the BTC USDT-M baseline
uv run python -m synthetic_data.validate --dataset synthetic_data/output/preview_60d

# Run Layer 1 walk-forward mechanical null backtest (0 Gemini calls)
uv run python research/backtest_rules.py --dataset synthetic_data/output/preview_60d --out research/results/mechanical_backtest.json

# Run Layer 2/3 evaluation preview (--mode dry-run = 0 Gemini calls; --mode live = opt-in quota run)
uv run python research/eval_models.py --dataset synthetic_data/output/preview_60d --mode dry-run --count 40 --golden 12 --out research/results/synthetic_eval_latest.json

# Render interactive editorial HTML report
uv run python research/render_report.py --dataset synthetic_data/output/preview_60d --backtest research/results/mechanical_backtest.json --eval research/results/synthetic_eval_latest.json --out research/results/synthetic_viability_report.html

# Optional: download public real BTC/USDT:USDT 1m + funding history for Out-of-Sample replay (0 Gemini calls)
uv run python research/fetch_history_dataset.py --days 90 --out synthetic_data/output/real_oos_90d
```
