"""Deterministic single-account 4-tier quota & Daily Organizational Chart coordinator."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from typing import Any, Literal
from zoneinfo import ZoneInfo

from btc_cli import config, model_roster, storage

TIER_ORDER: tuple[str, ...] = ("tier_0", "tier_1", "tier_2", "tier_3_wide")
ORCHESTRATOR_ROLES: tuple[str, ...] = ("orchestrator_defensive", "orchestrator_greedy")
SUBAGENT_ROLES: tuple[str, ...] = ("subagent_technical", "subagent_volume", "subagent_liquidation")
ALL_SLOT_ROLES: tuple[str, ...] = ORCHESTRATOR_ROLES + SUBAGENT_ROLES

Window = Literal["core_peak", "outer_peak", "off_peak"]

_ROLE_ALIASES = {
    "orchestrator": "orchestrator_defensive",
    "subagent": "subagent_technical",
}


def _as_utc(now_utc: datetime | None) -> datetime:
    if now_utc is None:
        return datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        return now_utc.replace(tzinfo=timezone.utc)
    return now_utc.astimezone(timezone.utc)


def _in_hour_range(hour: int, start: int, end: int) -> bool:
    if start < end:
        return start <= hour < end
    return hour >= start or hour < end


def window_for_hour(hour: int) -> Window:
    """Classify an hour in `PEAK_TIMEZONE` into core_peak, outer_peak, or off_peak."""
    if _in_hour_range(hour, config.CORE_PEAK_START_HOUR, config.CORE_PEAK_END_HOUR):
        return "core_peak"
    if _in_hour_range(hour, config.PEAK_START_HOUR, config.PEAK_END_HOUR):
        return "outer_peak"
    return "off_peak"


def is_peak_hours(now_utc: datetime | None = None) -> bool:
    """True during the configured peak volume window (core_peak or outer_peak)."""
    local_dt = _as_utc(now_utc).astimezone(ZoneInfo(config.PEAK_TIMEZONE))
    return window_for_hour(local_dt.hour) != "off_peak"


def slot_key(now_utc: datetime | None = None) -> str:
    """Current cadence slot ('HH:MM') in `PEAK_TIMEZONE`, floored to `CADENCE_MINUTES`."""
    local_dt = _as_utc(now_utc).astimezone(ZoneInfo(config.PEAK_TIMEZONE))
    cadence = config.CADENCE_MINUTES
    floored_min = (local_dt.minute // cadence) * cadence
    return f"{local_dt.hour:02d}:{floored_min:02d}"


def quota_day_key(now_utc: datetime | None = None) -> str:
    """Current quota day (YYYY-MM-DD) in Google AI Studio's reset timezone (America/Los_Angeles)."""
    reset_dt = _as_utc(now_utc).astimezone(ZoneInfo(config.QUOTA_RESET_TIMEZONE))
    return reset_dt.strftime("%Y-%m-%d")


def model_tier(model: str | None) -> str | None:
    """Return the tier key owning `model`, or None if unlisted."""
    if model is None:
        return None
    tiers = model_roster.active_tiers()
    for tier in TIER_ORDER:
        if model in tiers.get(tier, ()):
            return tier
    return None


def _ordered_tier_models(start_tier: str = "tier_0") -> list[str]:
    start_idx = TIER_ORDER.index(start_tier) if start_tier in TIER_ORDER else 0
    tiers = model_roster.active_tiers()
    ordered: list[str] = []
    for tier in TIER_ORDER[start_idx:]:
        ordered.extend(tiers.get(tier, ()))
    return ordered


def build_daily_chart(
    model_limits: dict[str, int] | None = None,
    excluded: Iterable[str] = (),
) -> dict[str, dict[str, str]]:
    """Build the 24h slot-by-role organizational chart at quota reset.

    Priority allocation order (best available tier -> wide fallback):
      1. core_peak Orchestrator (tier_0 -> lower tiers)
      2. outer_peak Orchestrator (tier_1 -> lower tiers)
      3. core_peak Subagents (tier_2 -> lower tiers, or surplus higher tiers)
      4. outer_peak Subagents (tier_2 -> lower tiers)
      5. off_peak Orchestrator (tier_3_wide, or surplus higher tiers if configured)
      6. off_peak Subagents (tier_3_wide)
    """
    limits = dict(model_roster.active_limits() if model_limits is None else model_limits)
    skip = set(excluded)
    budget = {m: (0 if m in skip else max(0, int(limits.get(m, 0)))) for m in limits}

    cadence = config.CADENCE_MINUTES
    slots: list[tuple[str, Window]] = []
    for hour in range(24):
        win = window_for_hour(hour)
        for minute in range(0, 60, cadence):
            slots.append((f"{hour:02d}:{minute:02d}", win))

    chart: dict[str, dict[str, str]] = {s: {} for s, _ in slots}

    # Priority queues: (target_window, role_group, preferred_start_tier)
    allocation_passes: tuple[tuple[Window, tuple[str, ...], str], ...] = (
        ("core_peak", ORCHESTRATOR_ROLES, "tier_0"),
        ("outer_peak", ORCHESTRATOR_ROLES, "tier_0"),
        ("core_peak", SUBAGENT_ROLES, "tier_0"),
        ("outer_peak", SUBAGENT_ROLES, "tier_0"),
        ("off_peak", ORCHESTRATOR_ROLES, "tier_3_wide"),
        ("off_peak", SUBAGENT_ROLES, "tier_3_wide"),
    )

    fallback_model = model_roster.active_tiers()["tier_3_wide"][0]

    def _take_best(start_tier: str) -> str:
        # Try preferred tier downward first; if empty, check remaining wide fallback.
        for candidate in _ordered_tier_models(start_tier):
            if budget.get(candidate, 0) > 0:
                budget[candidate] -= 1
                return candidate
        for candidate in _ordered_tier_models("tier_0"):
            if budget.get(candidate, 0) > 0:
                budget[candidate] -= 1
                return candidate
        return fallback_model

    for target_window, roles, start_tier in allocation_passes:
        for s_key, win in slots:
            if win != target_window:
                continue
            for role in roles:
                chart[s_key][role] = _take_best(start_tier)

    return chart


class QuotaCoordinator:
    """Tracks single-account daily per-model usage and routes calls via the reset-time organizational chart."""

    def __init__(self, state_path: str | os.PathLike | None = None) -> None:
        self._explicit_path = state_path
        self._damaged_disk = False
        self._state: dict[str, Any] = self._fresh_state(quota_day_key())
        self._loaded_from_disk = False

    @property
    def state_path(self) -> os.PathLike | str:
        return self._explicit_path if self._explicit_path is not None else config.QUOTA_STATE_FILE

    @staticmethod
    def _fresh_state(day_key: str) -> dict[str, Any]:
        return {
            "quota_day": day_key,
            "roster_id": model_roster.roster_id(),
            "daily_chart": build_daily_chart(),
            "used": {},
            "exhausted": [],
            "observed_limits": {},
            "alerts": [],
        }

    def _ensure_loaded(self, day_key: str, read_only: bool = False) -> None:
        if not self._loaded_from_disk:
            self._loaded_from_disk = True
            path = str(self.state_path)
            if os.path.exists(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        raw = json.load(f)
                    if not isinstance(raw, dict) or "quota_day" not in raw:
                        raise ValueError("invalid quota_state structure")
                    raw_chart = raw.get("daily_chart")
                    chart = raw_chart if isinstance(raw_chart, dict) and raw_chart else build_daily_chart()
                    self._state = {
                        "quota_day": str(raw.get("quota_day", day_key)),
                        "roster_id": raw.get("roster_id"),
                        "daily_chart": chart,
                        "used": {str(k): int(v) for k, v in dict(raw.get("used", {})).items()},
                        "exhausted": [str(m) for m in list(raw.get("exhausted", []))],
                        "observed_limits": {str(k): int(v) for k, v in dict(raw.get("observed_limits", {})).items()},
                        "alerts": list(raw.get("alerts", [])),
                    }
                except (OSError, json.JSONDecodeError, UnicodeDecodeError, ValueError, TypeError) as e:
                    logging.error(f"Could not read quota state {path}; using in-memory fallback without overwriting", exc_info=e)
                    self._damaged_disk = True
                    self._state = self._fresh_state(day_key)

        if self._state["quota_day"] != day_key:
            # New Pacific Time quota day: rebuild the daily organizational chart and reset counters.
            self._state = self._fresh_state(day_key)
            if not read_only:
                self._save()
        elif self._state.get("roster_id") != model_roster.roster_id():
            # The model scout wrote a new roster after today's chart was built: rebuild the chart
            # from it, keeping today's usage counts, exhausted models and alerts.
            self._state["roster_id"] = model_roster.roster_id()
            self._state["daily_chart"] = build_daily_chart()
            if not read_only:
                self._save()

    def _save(self) -> None:
        if self._damaged_disk:
            return
        path = self.state_path
        parent = os.path.dirname(os.fspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        storage.write_json_atomic(path, self._state)

    def _limit_for(self, model: str) -> int:
        observed = self._state["observed_limits"].get(model)
        if observed is not None:
            return int(observed)
        return int(model_roster.active_limits().get(model, 0))

    def is_exhausted(self, model: str, now_utc: datetime | None = None, read_only: bool = True) -> bool:
        """True if `model` was marked exhausted/404 for the current quota day."""
        self._ensure_loaded(quota_day_key(now_utc), read_only=read_only)
        return model in self._state["exhausted"]

    def remaining(self, model: str, now_utc: datetime | None = None, read_only: bool = False) -> int:
        day_key = quota_day_key(now_utc)
        self._ensure_loaded(day_key, read_only=read_only)
        if model in self._state["exhausted"]:
            return 0
        limit = self._limit_for(model)
        used = int(self._state["used"].get(model, 0))
        return max(0, limit - used)

    def assigned_model(self, role: str, now_utc: datetime | None = None, read_only: bool = False) -> str | None:
        """Model assigned by the reset-time organizational chart for the current slot and role."""
        utc_dt = _as_utc(now_utc)
        self._ensure_loaded(quota_day_key(utc_dt), read_only=read_only)
        canonical = _ROLE_ALIASES.get(role, role)
        if canonical not in ALL_SLOT_ROLES:
            raise ValueError(f"Unknown quota role: {role!r}")
        return self._state["daily_chart"].get(slot_key(utc_dt), {}).get(canonical)

    def select_model(
        self,
        role: str,
        now_utc: datetime | None = None,
        excluded: Iterable[str] = (),
        read_only: bool = False,
    ) -> str | None:
        """Pick the chart-assigned model for `role` at `now_utc`, cascading down tiers if unavailable."""
        utc_dt = _as_utc(now_utc)
        skip = set(excluded)
        assigned = self.assigned_model(role, utc_dt, read_only=read_only)
        if assigned and assigned not in skip and self.remaining(assigned, utc_dt, read_only=read_only) > 0:
            return assigned

        start_tier = model_tier(assigned) or ("tier_0" if is_peak_hours(utc_dt) else "tier_3_wide")
        for candidate in _ordered_tier_models(start_tier):
            if candidate in skip:
                continue
            if self.remaining(candidate, utc_dt, read_only=read_only) > 0:
                return candidate
        return None

    def record_call(self, model: str, now_utc: datetime | None = None) -> None:
        """Increment daily usage counter for `model` and persist atomically."""
        day_key = quota_day_key(now_utc)
        self._ensure_loaded(day_key)
        used = self._state["used"]
        used[model] = int(used.get(model, 0)) + 1
        limit = self._limit_for(model)
        if limit > 0 and used[model] >= limit and model not in self._state["exhausted"]:
            self._state["exhausted"].append(model)
        self._save()

    def mark_exhausted(
        self,
        model: str,
        now_utc: datetime | None = None,
        observed_limit: int | None = None,
        reason: str = "quota_exhausted",
    ) -> None:
        """Mark `model` exhausted for the current Pacific day and record an alert."""
        utc_dt = _as_utc(now_utc)
        day_key = quota_day_key(utc_dt)
        self._ensure_loaded(day_key)
        if observed_limit is not None and observed_limit > 0:
            self._state["observed_limits"][model] = int(observed_limit)
        if model not in self._state["exhausted"]:
            self._state["exhausted"].append(model)
        self._state["alerts"].append({
            "timestamp_utc": utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "model": model,
            "tier": model_tier(model),
            "reason": reason,
            "observed_limit": observed_limit,
        })
        self._save()

    def window_breakdown(self, now_utc: datetime | None = None, read_only: bool = False) -> dict[str, dict[str, list[str]]]:
        """Summarize models assigned per (window, role_group) in today's organizational chart."""
        utc_dt = _as_utc(now_utc)
        self._ensure_loaded(quota_day_key(utc_dt), read_only=read_only)
        chart = self._state["daily_chart"]
        summary: dict[str, dict[str, list[str]]] = {
            "core_peak": {"orchestrator": [], "subagents": []},
            "outer_peak": {"orchestrator": [], "subagents": []},
            "off_peak": {"orchestrator": [], "subagents": []},
        }
        for s_key in sorted(chart):
            hour = int(s_key.split(":")[0])
            win = window_for_hour(hour)
            slot_map = chart[s_key]
            for role in ORCHESTRATOR_ROLES:
                m = slot_map.get(role)
                if m and m not in summary[win]["orchestrator"]:
                    summary[win]["orchestrator"].append(m)
            for role in SUBAGENT_ROLES:
                m = slot_map.get(role)
                if m and m not in summary[win]["subagents"]:
                    summary[win]["subagents"].append(m)
        return summary

    def daily_plan_summary(self, now_utc: datetime | None = None, read_only: bool = False) -> dict[str, Any]:
        """Snapshot of the active window, slot assignments, daily breakdown, and per-model RPD."""
        utc_dt = _as_utc(now_utc)
        day_key = quota_day_key(utc_dt)
        self._ensure_loaded(day_key, read_only=read_only)
        peak_dt = utc_dt.astimezone(ZoneInfo(config.PEAK_TIMEZONE))
        current_slot = slot_key(utc_dt)
        models_status: dict[str, dict[str, Any]] = {}
        tiers = model_roster.active_tiers()
        for tier in TIER_ORDER:
            for model in tiers.get(tier, ()):
                limit = self._limit_for(model)
                used = int(self._state["used"].get(model, 0))
                exhausted = model in self._state["exhausted"]
                rem = 0 if exhausted else max(0, limit - used)
                models_status[model] = {
                    "tier": tier,
                    "limit": limit,
                    "used": used,
                    "remaining": rem,
                    "exhausted": exhausted,
                }
        return {
            "peak_timezone": config.PEAK_TIMEZONE,
            "local_time": peak_dt.strftime("%Y-%m-%d %H:%M"),
            "slot": current_slot,
            "window": window_for_hour(peak_dt.hour),
            "quota_day": day_key,
            "slot_assignments": {role: self.select_model(role, utc_dt, read_only=read_only) for role in ALL_SLOT_ROLES},
            "window_breakdown": self.window_breakdown(utc_dt, read_only=read_only),
            "models": models_status,
            "alerts": list(self._state["alerts"]),
        }
