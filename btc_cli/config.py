"""Settings: read from config.toml at the project root, checked, and exposed as module constants.

Always read a setting as `config.NAME` at call time, never `from btc_cli.config import NAME`:
tests rebind these names, and the output_beta fallback rebinds BASE_DIR.
"""

import os
import tomllib
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.toml"
# Overrides [paths] data_dir, e.g. a temporary folder for development runs (AGENTS.md §2.7).
DATA_DIR_ENV = "BTC_CLI_DATA_DIR"


class ConfigError(Exception):
    """config.toml is missing, unreadable, or holds a missing or impossible value."""


@dataclass(frozen=True)
class Settings:
    """Every value in config.toml, checked."""

    data_dir: str
    exchange_id: str
    market_type: str
    analysis_candles: int
    resolution_candles: int
    fee_rate: float
    slippage_bps: float
    exchange_timeout_seconds: int
    exchange_max_attempts: int
    primary_model: str
    fallback_model: str
    gemini_timeout_seconds: int
    gemini_max_attempts: int
    gemini_max_retry_wait_seconds: int
    primary_daily_limit: int
    fallback_daily_limit: int
    limits_checked_on: date
    limits_recheck_days: int
    swing_lookback: int
    volume_profile_bins: int
    vp_atr_bin_mult: float
    value_area_share: float
    vp_lookback_15m: int
    vp_lookback_4h: int
    risk_usd: float
    threat_buffer_atr: float
    min_stop_atr: float
    min_stop_4h_atr: float
    max_leverage: float
    min_rr_net: float
    max_target_4h_atr: float
    max_cost_r: float
    max_hold_hours: int
    analysis_max_age_seconds: int
    account_balance_usdt: float
    risk_per_trade_percent: float
    activity_gate_enabled: bool
    activity_gate_rvol_min: float
    activity_gate_rvol_lookback_days: int
    activity_gate_atr15_min_pct: float
    activity_gate_atr4h_min_pct: float
    activity_gate_checked_on: date
    activity_gate_recheck_days: int
    gemini_tiers: dict[str, tuple[str, ...]]
    peak_timezone: str
    core_peak_start_hour: int
    core_peak_end_hour: int
    peak_start_hour: int
    peak_end_hour: int
    cadence_minutes: int
    quota_reset_timezone: str
    gemini_model_limits: dict[str, int]
    scout_enabled: bool
    scout_auto_apply: bool
    scout_top_preference: tuple[str, ...]
    scout_default_limit_flash_lite: int
    scout_default_limit_other: int
    scout_learned_limit_days: int
    experiment_enabled: bool
    experiment_id: str
    experiment_arms: tuple[str, ...]
    experiment_control_model: str
    experiment_control_fallback_model: str
    experiment_arm_m_models: tuple[str, ...]
    experiment_arm_m_daily_budget_per_model: int


_KIND_NAMES = {
    int: "a whole number",
    float: "a number",
    str: "text in quotes",
    bool: "true or false",
    date: "a date without quotes, e.g. 2026-11-23",
}


def _value(raw: dict[str, Any], section: str, key: str, kind: type) -> Any:
    """One value of the expected type; an int is accepted where a float is expected."""
    try:
        value = raw[section][key]
    except (KeyError, TypeError) as e:
        raise ConfigError(f"[{section}] {key} is missing") from e
    if kind is float and type(value) is int:
        value = float(value)
    if type(value) is not kind:
        raise ConfigError(f"[{section}] {key} must be {_KIND_NAMES[kind]}, found {value!r}")
    if kind is str and not value.strip():
        raise ConfigError(f"[{section}] {key} must not be empty")
    return value


def _in_range(raw: dict[str, Any], section: str, key: str, kind: type, low: float, high: float | None = None, low_inclusive: bool = False) -> Any:
    value = _value(raw, section, key, kind)
    too_low = value < low if low_inclusive else value <= low
    if too_low or (high is not None and value > high):
        bound = f"at least {low}" if low_inclusive else f"greater than {low}"
        if high is not None:
            bound += f" and at most {high}"
        raise ConfigError(f"[{section}] {key} must be {bound}, found {value!r}")
    return value


def _timezone(raw: dict[str, Any], section: str, key: str) -> str:
    value = _value(raw, section, key, str)
    try:
        ZoneInfo(value)
    except (ZoneInfoNotFoundError, ValueError) as e:
        raise ConfigError(f"[{section}] {key} is not a valid timezone: {value!r}") from e
    return value


def _model_list(raw: dict[str, Any], section: str, key: str, limits: dict[str, int]) -> tuple[str, ...]:
    try:
        value = raw[section][key]
    except (KeyError, TypeError) as e:
        raise ConfigError(f"[{section}] {key} is missing") from e
    if not isinstance(value, list) or not value:
        raise ConfigError(f"[{section}] {key} must be a non-empty list of model names")
    models: list[str] = []
    for item in value:
        if type(item) is not str or not item.strip():
            raise ConfigError(f"[{section}] {key} must contain non-empty strings, found {item!r}")
        if item not in limits:
            raise ConfigError(f"[{section}] {key} lists unknown model {item!r} missing from [gemini_model_limits]")
        models.append(item)
    return tuple(models)


def _model_limits(raw: dict[str, Any], section: str) -> dict[str, int]:
    section_val = raw.get(section)
    if not isinstance(section_val, dict) or not section_val:
        raise ConfigError(f"[{section}] is missing or empty")
    limits: dict[str, int] = {}
    for model, limit in section_val.items():
        if type(model) is not str or not model.strip():
            raise ConfigError(f"[{section}] model name must be a non-empty string, found {model!r}")
        if type(limit) is not int or limit <= 0:
            raise ConfigError(f"[{section}] {model} must be a whole number greater than 0, found {limit!r}")
        limits[model] = limit
    return limits


def _name_list(raw: dict[str, Any], section: str, key: str) -> tuple[str, ...]:
    """A list of model names that may be empty and need not appear in [gemini_model_limits]."""
    try:
        value = raw[section][key]
    except (KeyError, TypeError) as e:
        raise ConfigError(f"[{section}] {key} is missing") from e
    if not isinstance(value, list) or any(type(v) is not str or not v.strip() for v in value):
        raise ConfigError(f"[{section}] {key} must be a list of model names")
    return tuple(value)


TIER_KEYS = ("tier_0", "tier_1", "tier_2", "tier_3_wide")
VALID_EXPERIMENT_ARMS = frozenset({"P", "NL", "RAW", "M", "B"})


def _experiment_arms(raw: dict[str, Any], section: str, key: str) -> tuple[str, ...]:
    try:
        value = raw[section][key]
    except (KeyError, TypeError) as e:
        raise ConfigError(f"[{section}] {key} is missing") from e
    if not isinstance(value, list) or not value:
        raise ConfigError(f"[{section}] {key} must be a non-empty list of arms")
    arms: list[str] = []
    seen: set[str] = set()
    for item in value:
        if type(item) is not str or item not in VALID_EXPERIMENT_ARMS:
            raise ConfigError(
                f"[{section}] {key} contains invalid arm {item!r}; allowed: {sorted(VALID_EXPERIMENT_ARMS)}"
            )
        if item in seen:
            raise ConfigError(f"[{section}] {key} contains duplicate arm {item!r}")
        seen.add(item)
        arms.append(item)
    return tuple(arms)


def _gemini_tiers(raw: dict[str, Any], section: str, limits: dict[str, int]) -> dict[str, tuple[str, ...]]:
    section_val = raw.get(section)
    if not isinstance(section_val, dict):
        raise ConfigError(f"[{section}] is missing")
    tiers: dict[str, tuple[str, ...]] = {}
    seen: dict[str, str] = {}
    for tier in TIER_KEYS:
        if tier not in section_val:
            raise ConfigError(f"[{section}] {tier} is missing")
        models = _model_list(raw, section, tier, limits)
        for model in models:
            if model in seen:
                raise ConfigError(f"[{section}] model {model!r} is duplicated in {seen[model]} and {tier}")
            seen[model] = tier
        tiers[tier] = models
    return tiers


def parse_settings(raw: dict[str, Any]) -> Settings:
    """Check parsed TOML and return the settings; raises ConfigError naming the bad value."""
    model_limits = _model_limits(raw, "gemini_model_limits")
    tiers = _gemini_tiers(raw, "gemini_tiers", model_limits)
    peak_start = _in_range(raw, "gemini_routing", "peak_start_hour", int, 0, 23, low_inclusive=True)
    peak_end = _in_range(raw, "gemini_routing", "peak_end_hour", int, 0, 23, low_inclusive=True)
    if peak_start == peak_end:
        raise ConfigError("[gemini_routing] peak_start_hour and peak_end_hour must differ")
    core_start = _in_range(raw, "gemini_routing", "core_peak_start_hour", int, 0, 23, low_inclusive=True)
    core_end = _in_range(raw, "gemini_routing", "core_peak_end_hour", int, 0, 23, low_inclusive=True)
    if core_start == core_end:
        raise ConfigError("[gemini_routing] core_peak_start_hour and core_peak_end_hour must differ")
    if peak_start < peak_end and not (peak_start <= core_start < core_end <= peak_end):
        raise ConfigError("[gemini_routing] core_peak hours must fall inside [peak_start_hour, peak_end_hour]")
    cadence = _value(raw, "gemini_routing", "cadence_minutes", int)
    if cadence not in (5, 10, 15, 20, 30, 60):
        raise ConfigError(f"[gemini_routing] cadence_minutes must divide 60 evenly (5, 10, 15, 20, 30, 60), found {cadence!r}")
    return Settings(
        data_dir=_value(raw, "paths", "data_dir", str),
        exchange_id=_value(raw, "market", "exchange_id", str),
        market_type=_value(raw, "market", "market_type", str),
        analysis_candles=_in_range(raw, "market", "analysis_candles", int, 0),
        resolution_candles=_in_range(raw, "market", "resolution_candles", int, 0),
        fee_rate=_in_range(raw, "costs", "fee_rate", float, 0, 0.05, low_inclusive=True),
        slippage_bps=_in_range(raw, "costs", "slippage_bps", float, 0, 500, low_inclusive=True),
        exchange_timeout_seconds=_in_range(raw, "exchange_requests", "timeout_seconds", int, 0),
        exchange_max_attempts=_in_range(raw, "exchange_requests", "max_attempts", int, 1, 3, low_inclusive=True),
        primary_model=_value(raw, "gemini", "primary_model", str),
        fallback_model=_value(raw, "gemini", "fallback_model", str),
        gemini_timeout_seconds=_in_range(raw, "gemini_requests", "timeout_seconds", int, 0),
        gemini_max_attempts=_in_range(raw, "gemini_requests", "max_attempts", int, 1, 3, low_inclusive=True),
        gemini_max_retry_wait_seconds=_in_range(raw, "gemini_requests", "max_retry_wait_seconds", int, 0, low_inclusive=True),
        primary_daily_limit=_in_range(raw, "gemini_quota", "primary_daily_limit", int, 0),
        fallback_daily_limit=_in_range(raw, "gemini_quota", "fallback_daily_limit", int, 0),
        limits_checked_on=_value(raw, "gemini_quota", "limits_checked_on", date),
        limits_recheck_days=_in_range(raw, "gemini_quota", "recheck_every_days", int, 0),
        swing_lookback=_in_range(raw, "indicators", "swing_lookback", int, 0),
        volume_profile_bins=_in_range(raw, "indicators", "volume_profile_bins", int, 0),
        vp_atr_bin_mult=_in_range(raw, "indicators", "vp_atr_bin_mult", float, 0, 5.0),
        value_area_share=_in_range(raw, "indicators", "value_area_share", float, 0, 1),
        vp_lookback_15m=_in_range(raw, "indicators", "vp_lookback_15m", int, 20, low_inclusive=True),
        vp_lookback_4h=_in_range(raw, "indicators", "vp_lookback_4h", int, 20, low_inclusive=True),
        risk_usd=_in_range(raw, "operator", "risk_usd", float, 0),
        threat_buffer_atr=_in_range(raw, "operator", "threat_buffer_atr", float, 0, low_inclusive=True),
        min_stop_atr=_in_range(raw, "operator", "min_stop_atr", float, 0),
        min_stop_4h_atr=_in_range(raw, "operator", "min_stop_4h_atr", float, 0, low_inclusive=True),
        max_leverage=_in_range(raw, "operator", "max_leverage", float, 0, 20.0),
        min_rr_net=_in_range(raw, "operator", "min_rr_net", float, 0),
        max_target_4h_atr=_in_range(raw, "operator", "max_target_4h_atr", float, 0),
        max_cost_r=_in_range(raw, "operator", "max_cost_r", float, 0, 1.0),
        max_hold_hours=_in_range(raw, "operator", "max_hold_hours", int, 0, 168),
        analysis_max_age_seconds=_in_range(raw, "operator", "analysis_max_age_seconds", int, 0),
        account_balance_usdt=_in_range(raw, "operator", "account_balance_usdt", float, 0),
        risk_per_trade_percent=_in_range(raw, "operator", "risk_per_trade_percent", float, 0, 100),
        activity_gate_enabled=_value(raw, "activity_gate", "enabled", bool),
        activity_gate_rvol_min=_in_range(raw, "activity_gate", "rvol_min", float, 0, low_inclusive=True),
        activity_gate_rvol_lookback_days=_in_range(raw, "activity_gate", "rvol_lookback_days", int, 1, low_inclusive=True),
        activity_gate_atr15_min_pct=_in_range(raw, "activity_gate", "atr15_min_pct", float, 0, low_inclusive=True),
        activity_gate_atr4h_min_pct=_in_range(raw, "activity_gate", "atr4h_min_pct", float, 0, low_inclusive=True),
        activity_gate_checked_on=_value(raw, "activity_gate", "thresholds_checked_on", date),
        activity_gate_recheck_days=_in_range(raw, "activity_gate", "recheck_every_days", int, 0),
        gemini_tiers=tiers,
        peak_timezone=_timezone(raw, "gemini_routing", "peak_timezone"),
        core_peak_start_hour=core_start,
        core_peak_end_hour=core_end,
        peak_start_hour=peak_start,
        peak_end_hour=peak_end,
        cadence_minutes=cadence,
        quota_reset_timezone=_timezone(raw, "gemini_routing", "quota_reset_timezone"),
        gemini_model_limits=model_limits,
        scout_enabled=_value(raw, "model_scout", "enabled", bool),
        scout_auto_apply=_value(raw, "model_scout", "auto_apply", bool),
        scout_top_preference=_name_list(raw, "model_scout", "top_preference"),
        scout_default_limit_flash_lite=_in_range(raw, "model_scout", "default_limit_flash_lite", int, 0),
        scout_default_limit_other=_in_range(raw, "model_scout", "default_limit_other", int, 0),
        scout_learned_limit_days=_in_range(raw, "model_scout", "learned_limit_days", int, 0),
        experiment_enabled=_value(raw, "experiment", "enabled", bool),
        experiment_id=_value(raw, "experiment", "experiment_id", str),
        experiment_arms=_experiment_arms(raw, "experiment", "arms"),
        experiment_control_model=_value(raw, "experiment", "control_model", str),
        experiment_control_fallback_model=_value(raw, "experiment", "control_fallback_model", str),
        experiment_arm_m_models=_name_list(raw, "experiment", "arm_m_models"),
        experiment_arm_m_daily_budget_per_model=_in_range(raw, "experiment", "arm_m_daily_budget_per_model", int, 0, low_inclusive=True),
    )


def resolve_data_dir(setting: str, override: str | None) -> Path:
    """The data folder as an absolute path: the override if set, else the setting; relative paths start at the project root."""
    chosen = Path(override if override and override.strip() else setting).expanduser()
    if not chosen.is_absolute():
        chosen = PROJECT_ROOT / chosen
    return chosen.resolve()


def load_settings(path: Path = CONFIG_FILE) -> Settings:
    """Read and check a settings file."""
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except FileNotFoundError as e:
        raise ConfigError(f"settings file not found: {path}") from e
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path.name} is not valid TOML: {e}") from e
    return parse_settings(raw)


try:
    _settings = load_settings()
except ConfigError as e:
    # Raised while the program starts: a one-line message instead of a traceback.
    raise SystemExit(f"Settings error in {CONFIG_FILE.name}: {e}") from e

# [paths]: every path is absolute, built from the project root (AGENTS.md §5), never from
# the folder the command was started in.
DATA_DIR = resolve_data_dir(_settings.data_dir, os.environ.get(DATA_DIR_ENV))
# Output root for recorded data. The analyze pipeline rebinds this to BETA_DIR for the rest
# of the process once any agent uses the fallback model (known P0 bug, TODO.md "Two ledgers
# per strategy").
BASE_DIR = DATA_DIR / "output_alpha"
BETA_DIR = DATA_DIR / "output_beta"
LOGS_DIR = DATA_DIR / "logs"
ERROR_LOG = DATA_DIR / "error.log"
# One run at a time per data folder (see storage.run_lock). Never delete it to "unstick" a run.
LOCK_FILE = DATA_DIR / "run.lock"
QUOTA_STATE_FILE = DATA_DIR / "quota_state.json"
LAST_RUN_FILE = DATA_DIR / "last_run.json"
# Inputs for the `mock` command: part of the project, not data.
MOCK_DIR = PROJECT_ROOT / "mock_json"

# [market]: data.create_exchange() builds the exchange from EXCHANGE_ID, so the source
# written into every record is the one actually used.
EXCHANGE_ID = _settings.exchange_id
MARKET_TYPE = _settings.market_type
ANALYSIS_CANDLES = _settings.analysis_candles
RESOLUTION_CANDLES = _settings.resolution_candles

# [costs]
FEE_RATE = _settings.fee_rate
SLIPPAGE_BPS = _settings.slippage_bps

# [exchange_requests]
EXCHANGE_TIMEOUT_SECONDS = _settings.exchange_timeout_seconds
EXCHANGE_MAX_ATTEMPTS = _settings.exchange_max_attempts

# [gemini]
PRIMARY_MODEL = _settings.primary_model
FALLBACK_MODEL = _settings.fallback_model

# [gemini_requests]
GEMINI_TIMEOUT_SECONDS = _settings.gemini_timeout_seconds
GEMINI_MAX_ATTEMPTS = _settings.gemini_max_attempts
GEMINI_MAX_RETRY_WAIT_SECONDS = _settings.gemini_max_retry_wait_seconds

# [gemini_quota]
PRIMARY_DAILY_LIMIT = _settings.primary_daily_limit
FALLBACK_DAILY_LIMIT = _settings.fallback_daily_limit
LIMITS_CHECKED_ON = _settings.limits_checked_on
LIMITS_RECHECK_DAYS = _settings.limits_recheck_days

# [indicators]
SWING_LOOKBACK = _settings.swing_lookback
VOLUME_PROFILE_BINS = _settings.volume_profile_bins
VP_ATR_BIN_MULT = _settings.vp_atr_bin_mult
VALUE_AREA_SHARE = _settings.value_area_share
VP_LOOKBACK = {"15m": _settings.vp_lookback_15m, "4h": _settings.vp_lookback_4h}

# [operator]
RISK_USD = _settings.risk_usd
THREAT_BUFFER_ATR = _settings.threat_buffer_atr
MIN_STOP_ATR = _settings.min_stop_atr
MIN_STOP_4H_ATR = _settings.min_stop_4h_atr
MAX_LEVERAGE = _settings.max_leverage
MIN_RR_NET = _settings.min_rr_net
MAX_TARGET_4H_ATR = _settings.max_target_4h_atr
MAX_COST_R = _settings.max_cost_r
MAX_HOLD_HOURS = _settings.max_hold_hours
ANALYSIS_MAX_AGE_SECONDS = _settings.analysis_max_age_seconds
ACCOUNT_BALANCE_USDT = _settings.account_balance_usdt
RISK_PER_TRADE_PERCENT = _settings.risk_per_trade_percent

# [activity_gate]
ACTIVITY_GATE_ENABLED = _settings.activity_gate_enabled
ACTIVITY_GATE_RVOL_MIN = _settings.activity_gate_rvol_min
ACTIVITY_GATE_RVOL_LOOKBACK_DAYS = _settings.activity_gate_rvol_lookback_days
ACTIVITY_GATE_ATR15_MIN_PCT = _settings.activity_gate_atr15_min_pct
ACTIVITY_GATE_ATR4H_MIN_PCT = _settings.activity_gate_atr4h_min_pct
ACTIVITY_GATE_CHECKED_ON = _settings.activity_gate_checked_on
ACTIVITY_GATE_RECHECK_DAYS = _settings.activity_gate_recheck_days

# [gemini_tiers], [gemini_routing] & [gemini_model_limits]
GEMINI_TIERS = _settings.gemini_tiers
PEAK_TIMEZONE = _settings.peak_timezone
CORE_PEAK_START_HOUR = _settings.core_peak_start_hour
CORE_PEAK_END_HOUR = _settings.core_peak_end_hour
PEAK_START_HOUR = _settings.peak_start_hour
PEAK_END_HOUR = _settings.peak_end_hour
CADENCE_MINUTES = _settings.cadence_minutes
QUOTA_RESET_TIMEZONE = _settings.quota_reset_timezone
GEMINI_MODEL_LIMITS = _settings.gemini_model_limits

# [model_scout]
SCOUT_ENABLED = _settings.scout_enabled
SCOUT_AUTO_APPLY = _settings.scout_auto_apply
SCOUT_TOP_PREFERENCE = _settings.scout_top_preference
SCOUT_DEFAULT_LIMIT_FLASH_LITE = _settings.scout_default_limit_flash_lite
SCOUT_DEFAULT_LIMIT_OTHER = _settings.scout_default_limit_other
SCOUT_LEARNED_LIMIT_DAYS = _settings.scout_learned_limit_days

# [experiment]
EXPERIMENT_ENABLED = _settings.experiment_enabled
EXPERIMENT_ID = _settings.experiment_id
EXPERIMENT_ARMS = _settings.experiment_arms
EXPERIMENT_CONTROL_MODEL = _settings.experiment_control_model
EXPERIMENT_CONTROL_FALLBACK_MODEL = _settings.experiment_control_fallback_model
EXPERIMENT_ARM_M_MODELS = _settings.experiment_arm_m_models
EXPERIMENT_ARM_M_DAILY_BUDGET_PER_MODEL = _settings.experiment_arm_m_daily_budget_per_model

# Record versions (AGENTS.md §6), written into every record. Kept in code, not config.toml,
# because they describe the code and settings together.
# SCHEMA_VERSION: bump when a record's structure changes. Records without it are schema 0.
# STRATEGY_VERSION: bump for any §2.4 change, including a [frozen] value in config.toml
# (owner decision 2026-10-07). "0.x" versions are warm-up data; "1.0" is the first official
# version, once Phase 1 is complete. Records without it are legacy "0.0".
SCHEMA_VERSION = 2
STRATEGY_VERSION = "0.4"  # 0.4 (owner 2026-12-04): live-price fields, VP lookbacks, target gate, Python-checked targets, liq-level fix, grounded prompts
