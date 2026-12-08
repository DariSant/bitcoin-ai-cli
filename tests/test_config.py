"""Tests for btc_cli.config: loading and checking config.toml."""

import copy
import dataclasses
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from btc_cli import config

# The frozen values (AGENTS.md §2.4) for strategy_version "0.4". 0.1 = the values hardcoded before
# config.toml; 0.2 changed only the fallback model (gemini-2.5-flash -> gemini-3.1-flash-lite, owner 2026-11-23);
# 0.4 added the Volume Profile lookbacks (vp_lookback_15m / vp_lookback_4h, owner 2026-12-04).
FROZEN = dict(
    exchange_id="binanceusdm",
    market_type="future",
    analysis_candles=1000,
    resolution_candles=100,
    fee_rate=0.0005,
    slippage_bps=2.0,
    primary_model="gemini-3.5-flash-lite",
    fallback_model="gemini-3.1-flash-lite",
    swing_lookback=20,
    volume_profile_bins=10,
    vp_atr_bin_mult=0.25,
    value_area_share=0.70,
    vp_lookback_15m=672,
    vp_lookback_4h=180,
    risk_usd=100.0,
    threat_buffer_atr=0.5,
    min_stop_atr=1.0,
    min_stop_4h_atr=0.5,
    max_leverage=3.0,
    min_rr_net=1.5,
    max_target_4h_atr=3.0,
    max_cost_r=0.30,
    max_hold_hours=24,
    analysis_max_age_seconds=600,
    account_balance_usdt=10000.0,
    risk_per_trade_percent=1.0,
    activity_gate_enabled=True,
    activity_gate_rvol_min=0.5,
    activity_gate_rvol_lookback_days=20,
    activity_gate_atr15_min_pct=0.15,
    activity_gate_atr4h_min_pct=0.60,
)
# Settings that change where files go or how calls are retried, not which trades are taken.
NOT_FROZEN = {
    "data_dir",
    "exchange_timeout_seconds", "exchange_max_attempts",
    "gemini_timeout_seconds", "gemini_max_attempts", "gemini_max_retry_wait_seconds",
    "primary_daily_limit", "fallback_daily_limit", "limits_checked_on", "limits_recheck_days",
    "activity_gate_checked_on", "activity_gate_recheck_days",
    "gemini_tiers", "peak_timezone", "core_peak_start_hour", "core_peak_end_hour",
    "peak_start_hour", "peak_end_hour", "cadence_minutes", "quota_reset_timezone",
    "gemini_model_limits",
    "scout_enabled", "scout_auto_apply", "scout_top_preference",
    "scout_default_limit_flash_lite", "scout_default_limit_other", "scout_learned_limit_days",
    "experiment_enabled", "experiment_id", "experiment_arms",
    "experiment_control_model", "experiment_control_fallback_model",
    "experiment_arm_m_models", "experiment_arm_m_daily_budget_per_model",
}


def raw_settings() -> dict:
    with open(config.CONFIG_FILE, "rb") as f:
        return tomllib.load(f)


def test_config_toml_holds_the_frozen_strategy_values():
    """Strategy freeze guard (AGENTS.md §2.4).

    If this fails because a value in config.toml was changed on purpose, that change needs the
    owner's approval, a STRATEGY_VERSION bump and a CHANGELOG entry. Then update this test.
    """
    assert config.STRATEGY_VERSION == "0.4"
    settings = dataclasses.asdict(config.load_settings())
    assert {k: v for k, v in settings.items() if k not in NOT_FROZEN} == FROZEN


def test_every_setting_is_classified_as_frozen_or_not():
    """A new setting must be added to FROZEN or NOT_FROZEN, so the guard can't silently miss it."""
    fields = {f.name for f in dataclasses.fields(config.Settings)}
    assert fields == set(FROZEN) | NOT_FROZEN
    assert not set(FROZEN) & NOT_FROZEN


def test_module_constants_mirror_the_settings():
    assert (config.EXCHANGE_ID, config.MARKET_TYPE) == ("binanceusdm", "future")
    assert (config.FEE_RATE, config.SLIPPAGE_BPS) == (0.0005, 2.0)
    assert (config.PRIMARY_MODEL, config.FALLBACK_MODEL) == (FROZEN["primary_model"], FROZEN["fallback_model"])
    assert config.RISK_USD == 100.0 and type(config.RISK_USD) is float
    assert config.MAX_LEVERAGE == 3.0 and config.MIN_RR_NET == 1.5
    assert config.VALUE_AREA_SHARE == 0.70
    assert config.VP_ATR_BIN_MULT == 0.25
    assert config.ACTIVITY_GATE_ENABLED is True
    assert config.ANALYSIS_MAX_AGE_SECONDS == 600


def test_an_int_is_accepted_where_a_float_is_expected():
    raw = raw_settings()
    raw["operator"]["risk_usd"] = 100
    settings = config.parse_settings(raw)
    assert settings.risk_usd == 100.0 and type(settings.risk_usd) is float


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("operator", "risk_usd", 0, "greater than 0"),
        ("operator", "risk_usd", -5.0, "greater than 0"),
        ("operator", "risk_usd", "100", "must be a number"),
        ("operator", "threat_buffer_atr", -0.1, "at least 0"),
        ("operator", "risk_per_trade_percent", 150.0, "at most 100"),
        ("operator", "analysis_max_age_seconds", 600.5, "must be a whole number"),
        ("market", "analysis_candles", True, "must be a whole number"),
        ("market", "exchange_id", "  ", "must not be empty"),
        ("indicators", "value_area_share", 1.5, "at most 1"),
        ("indicators", "volume_profile_bins", 0, "greater than 0"),
        ("indicators", "vp_atr_bin_mult", 0, "greater than 0"),
        ("costs", "fee_rate", -0.001, "at least 0"),
        ("costs", "slippage_bps", 600.0, "at most 500"),
        ("operator", "max_leverage", 0, "greater than 0"),
        ("operator", "min_rr_net", 0, "greater than 0"),
        ("operator", "max_cost_r", 1.5, "at most 1.0"),
        ("operator", "max_hold_hours", 200, "at most 168"),
        ("activity_gate", "enabled", "yes", "true or false"),
        ("activity_gate", "rvol_lookback_days", 0, "at least 1"),
        ("activity_gate", "thresholds_checked_on", "2026-12-03", "must be a date without quotes"),
        ("gemini_requests", "max_attempts", 4, "at most 3"),
        ("exchange_requests", "max_attempts", 0, "at least 1"),
        ("exchange_requests", "timeout_seconds", 0, "greater than 0"),
        ("gemini_requests", "max_attempts", 0, "at least 1"),
        ("gemini_requests", "timeout_seconds", 0, "greater than 0"),
        ("gemini_requests", "max_retry_wait_seconds", -1, "at least 0"),
        ("gemini_quota", "primary_daily_limit", 0, "greater than 0"),
        ("gemini_quota", "recheck_every_days", 0, "greater than 0"),
        ("gemini_quota", "limits_checked_on", "2026-11-23", "must be a date without quotes"),
        ("gemini_routing", "peak_timezone", "Mars/Olympus", "not a valid timezone"),
        ("gemini_routing", "quota_reset_timezone", "Invalid/Zone", "not a valid timezone"),
        ("gemini_routing", "peak_start_hour", 24, "at most 23"),
        ("gemini_routing", "peak_end_hour", -1, "at least 0"),
        ("gemini_routing", "cadence_minutes", 7, "divide 60 evenly"),
        ("gemini_tiers", "tier_0", [], "non-empty list"),
        ("gemini_tiers", "tier_0", ["gemini-unknown-model"], "missing from \\[gemini_model_limits\\]"),
        ("gemini_model_limits", "gemini-4-hydrogen", 0, "greater than 0"),
        ("gemini_model_limits", "gemini-4-hydrogen", True, "greater than 0"),
        ("experiment", "enabled", "yes", "true or false"),
        ("experiment", "experiment_id", "   ", "must not be empty"),
        ("experiment", "arms", [], "non-empty list"),
        ("experiment", "arms", ["P", "BOGUS"], "invalid arm"),
        ("experiment", "arms", ["P", "P"], "duplicate arm"),
        ("experiment", "arm_m_daily_budget_per_model", -1, "at least 0"),
    ],
)
def test_impossible_values_are_rejected_with_a_clear_message(section, key, value, message):
    raw = copy.deepcopy(raw_settings())
    raw[section][key] = value
    with pytest.raises(config.ConfigError, match=message) as raised:
        config.parse_settings(raw)
    assert f"[{section}] {key}" in str(raised.value)


def test_the_quota_check_date_is_a_toml_date():
    from datetime import date

    assert type(config.LIMITS_CHECKED_ON) is date


def test_a_missing_value_is_named():
    raw = raw_settings()
    del raw["gemini"]["fallback_model"]
    with pytest.raises(config.ConfigError, match=r"\[gemini\] fallback_model is missing"):
        config.parse_settings(raw)


def test_a_missing_section_is_named():
    raw = raw_settings()
    del raw["operator"]
    with pytest.raises(config.ConfigError, match=r"\[operator\] risk_usd is missing"):
        config.parse_settings(raw)


def test_identical_peak_start_and_end_hours_are_rejected():
    raw = raw_settings()
    raw["gemini_routing"]["peak_start_hour"] = 12
    raw["gemini_routing"]["peak_end_hour"] = 12
    with pytest.raises(config.ConfigError, match="peak_start_hour and peak_end_hour must differ"):
        config.parse_settings(raw)


def test_tier_validation_rejects_missing_tier_duplicate_model_and_bad_core_peak():
    raw = raw_settings()
    del raw["gemini_tiers"]["tier_2"]
    with pytest.raises(config.ConfigError, match=r"\[gemini_tiers\] tier_2 is missing"):
        config.parse_settings(raw)

    raw = raw_settings()
    raw["gemini_tiers"]["tier_1"] = ["gemini-4-hydrogen"]
    with pytest.raises(config.ConfigError, match="duplicated"):
        config.parse_settings(raw)

    raw = raw_settings()
    raw["gemini_routing"]["core_peak_start_hour"] = 10
    with pytest.raises(config.ConfigError, match="core_peak hours must fall inside"):
        config.parse_settings(raw)


def test_unreadable_files_raise_config_error(tmp_path):
    with pytest.raises(config.ConfigError, match="not found"):
        config.load_settings(tmp_path / "missing.toml")
    broken = tmp_path / "broken.toml"
    broken.write_text("[market\nexchange_id = ", encoding="utf-8")
    with pytest.raises(config.ConfigError, match="not valid TOML"):
        config.load_settings(broken)


# --- Data folder (AGENTS.md §5: paths from the project root, not the current folder) ---

def test_the_default_data_folder_is_the_project_root():
    assert config.load_settings().data_dir == "."
    assert config.resolve_data_dir(".", None) == config.PROJECT_ROOT


def test_a_relative_data_folder_starts_at_the_project_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert config.resolve_data_dir("data", None) == config.PROJECT_ROOT / "data"


def test_an_absolute_data_folder_is_used_as_is(tmp_path):
    assert config.resolve_data_dir(str(tmp_path), None) == tmp_path.resolve()


def test_the_environment_override_wins_unless_blank(tmp_path):
    assert config.resolve_data_dir(".", str(tmp_path)) == tmp_path.resolve()
    assert config.resolve_data_dir(".", "  ") == config.PROJECT_ROOT


def test_every_data_path_is_absolute_and_inside_the_data_folder():
    for path in (config.BASE_DIR, config.BETA_DIR, config.LOGS_DIR, config.ERROR_LOG):
        assert Path(path).is_absolute()
        assert Path(path).parent == Path(config.DATA_DIR)


def test_the_environment_override_reaches_a_fresh_process(tmp_path):
    """BTC_CLI_DATA_DIR is read when the program starts. Only btc_cli.config is imported, so no .env is read."""
    env = {**os.environ, config.DATA_DIR_ENV: str(tmp_path)}
    script = "from btc_cli import config; print(config.DATA_DIR); print(config.BASE_DIR)"
    out = subprocess.run([sys.executable, "-c", script], cwd=config.PROJECT_ROOT, env=env, capture_output=True, text=True, check=True)
    assert out.stdout.splitlines() == [str(tmp_path.resolve()), str(tmp_path.resolve() / "output_alpha")]


def test_experiment_settings_load_cleanly():
    settings = config.load_settings()
    assert settings.experiment_enabled is True
    assert settings.experiment_id == "oracle-2026-12"
    assert settings.experiment_arms == ("P", "NL", "RAW", "M", "B")
    assert settings.experiment_control_model == "gemini-3.5-flash-lite"
    assert settings.experiment_control_fallback_model == "gemini-3.1-flash-lite"
    assert settings.experiment_arm_m_models == ("gemini-4-hydrogen", "gemini-3.8-flash")
    assert settings.experiment_arm_m_daily_budget_per_model == 20
