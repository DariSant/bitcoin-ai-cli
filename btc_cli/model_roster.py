"""The model roster the daily scout writes, and which tiers and limits routing uses.

`btc_cli/model_scout.py` writes `<data folder>/model_roster.json` once per quota day. When
`[model_scout] enabled` and `auto_apply` are on and the file is valid, routing uses its tiers and
limits; otherwise it uses `[gemini_tiers]` / `[gemini_model_limits]` from config.toml.

Kept free of agents/quota_router imports so quota_router can import it.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from btc_cli import config

TIER_KEYS = ("tier_0", "tier_1", "tier_2", "tier_3_wide")

_cache: dict[str, Any] = {"key": None, "roster": None}


def roster_path() -> Path:
    return Path(config.DATA_DIR) / "model_roster.json"


def is_valid(roster: Any) -> bool:
    """A roster routing can use: every tier is a list of names, tier_3_wide is not empty, every model has a limit > 0."""
    if not isinstance(roster, dict):
        return False
    tiers, limits = roster.get("tiers"), roster.get("limits")
    if not isinstance(tiers, dict) or not isinstance(limits, dict):
        return False
    for key in TIER_KEYS:
        models = tiers.get(key)
        if not isinstance(models, list) or not all(isinstance(m, str) and m for m in models):
            return False
    if not tiers["tier_3_wide"]:
        return False
    named = [m for key in TIER_KEYS for m in tiers[key]]
    if len(named) != len(set(named)):
        return False
    return all(isinstance(limits.get(m), int) and limits[m] > 0 for m in named)


def read_roster() -> dict | None:
    """The roster file if it exists and is valid, regardless of the auto_apply setting; None otherwise."""
    path = roster_path()
    try:
        stat = os.stat(path)
    except OSError:
        return None
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _cache["key"] == key:
        return _cache["roster"]
    roster = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if is_valid(raw):
            roster = raw
        else:
            logging.error(f"Model roster {path} is not valid; routing uses config.toml tiers")
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as e:
        logging.error(f"Could not read model roster {path}; routing uses config.toml tiers", exc_info=e)
    _cache["key"], _cache["roster"] = key, roster
    return roster


def active_roster() -> dict | None:
    """The roster routing should follow, or None to use config.toml."""
    if not (config.SCOUT_ENABLED and config.SCOUT_AUTO_APPLY):
        return None
    return read_roster()


def active_tiers() -> dict[str, tuple[str, ...]]:
    roster = active_roster()
    if roster is None:
        return config.GEMINI_TIERS
    return {key: tuple(roster["tiers"][key]) for key in TIER_KEYS}


def active_limits() -> dict[str, int]:
    roster = active_roster()
    if roster is None:
        return config.GEMINI_MODEL_LIMITS
    return {**config.GEMINI_MODEL_LIMITS, **{m: int(v) for m, v in roster["limits"].items()}}


def roster_id() -> str | None:
    """Identifies the roster in use, so a daily chart built from another roster can be rebuilt."""
    roster = active_roster()
    if roster is None:
        return None
    return f"{roster.get('quota_day')}@{roster.get('created_utc')}"
