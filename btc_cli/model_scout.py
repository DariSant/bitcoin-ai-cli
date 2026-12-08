"""Daily model scout: which Gemini models answer today, ranked into routing tiers (best first).

Once per quota day (Google resets at midnight Pacific), the first `run` at least
SCOUT_DELAY_MINUTES after the reset calls `ensure_today()` before any trading call. It:

1. lists the text models the key can call, plus every model config.toml names; if a quota-reader
   key is set up (btc_cli/quota_limits.py), reads Google's own free-tier limit for each model;
2. sends each candidate one tiny call ("probe"): it counts against that model's daily quota.
   Models Google lists with no free tier are not probed;
3. ranks the models that answered (Flash / Flash-Lite by version, newest first; codename models by
   [model_scout] top_preference) and writes <data folder>/model_roster.json (btc_cli/model_roster.py);
4. appends a report line to logs/model_scout.jsonl.

If anything fails, the previous roster (or config.toml) stays in use: the scout never blocks a run.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from google.genai import errors

from btc_cli import agents, config, model_roster, quota_limits, storage
from btc_cli.console import console
from btc_cli.quota_router import QuotaCoordinator, quota_day_key

UNLIMITED_DAILY_BUDGET = 10_000  # stands in for Google's "unlimited" (-1) daily limit
SCOUT_DELAY_MINUTES = 5  # after the quota reset, so a probe never hits the previous day's used-up quota
PROBE_PROMPT = "Reply with the single word OK."
PROBE_CONFIG = {"max_output_tokens": 16}

_VERSIONED = re.compile(r"^gemini-(\d+(?:\.\d+)?)-(flash-lite|flash|pro)$")
_CODENAME = re.compile(r"^gemini-(\d+)-([a-z]+)$")


class ScoutAuthError(Exception):
    """The key was refused (401/403): no probe result can be trusted."""


def classify(name: str) -> tuple[str, tuple[int, ...]] | None:
    """(family, version) for a model name: family is flash-lite, flash, pro or codename; None if not rankable."""
    match = _VERSIONED.match(name)
    if match:
        return match.group(2), tuple(int(p) for p in match.group(1).split("."))
    match = _CODENAME.match(name)
    if match and match.group(2) not in ("flash", "pro", "lite"):
        return "codename", (int(match.group(1)),)
    return None


def candidate_models(listed: list[str]) -> list[str]:
    """Models worth probing: listed Flash / Flash-Lite / codename models, plus every model config.toml names.

    Codename models are probed only when top_preference names them (their rank can't be guessed);
    Pro models only when named in config.toml or top_preference.
    """
    configured = {m for models in config.GEMINI_TIERS.values() for m in models} | set(config.SCOUT_TOP_PREFERENCE)
    chosen = set(configured)
    for name in listed:
        kind = classify(name)
        if kind and kind[0] in ("flash", "flash-lite"):
            chosen.add(name)
    return sorted(chosen)


def unranked_models(listed: list[str]) -> list[str]:
    """Listed models the scout won't use on its own (codename or Pro models missing from top_preference)."""
    configured = {m for models in config.GEMINI_TIERS.values() for m in models} | set(config.SCOUT_TOP_PREFERENCE)
    return sorted(
        name for name in listed
        if name not in configured and (kind := classify(name)) is not None and kind[0] in ("codename", "pro")
    )


def served_as(requested: str, model_version: str | None) -> str | None:
    """The other model Google actually used, or None if `requested` answered itself.

    Google silently routes retired models to their replacement (e.g. gemini-2.5-flash -> gemini-3.8-flash),
    and the reply's `model_version` names the model that answered. A suffix such as "-001" is the same model.
    """
    if not model_version:
        return None
    served = model_version.removeprefix("models/")
    # Only a numeric version suffix counts as the same model: gemini-3.5-flash-lite is not gemini-3.5-flash.
    if served == requested or re.fullmatch(re.escape(requested) + r"-\d+", served):
        return None
    return served


def probe(client: Any, model: str) -> dict[str, Any]:
    """One tiny call. status: OK, REDIRECTED (answered by another model), GONE (404), NO_QUOTA (429),
    TRANSIENT (5xx/timeout), ERROR (other)."""
    try:
        response = client.models.generate_content(model=model, contents=PROBE_PROMPT, config=PROBE_CONFIG)
        target = served_as(model, getattr(response, "model_version", None))
        if target:
            return {"status": "REDIRECTED", "served_by": target}
        return {"status": "OK"}
    except errors.APIError as e:
        if e.code in (401, 403):
            raise ScoutAuthError(str(e)) from e
        if e.code == 404:
            return {"status": "GONE", "error": str(e)[:200]}
        if e.code == 429:
            return {"status": "NO_QUOTA", "observed_limit": agents._per_day_observed_limit(e), "error": str(e)[:200]}
        if e.code is not None and e.code >= 500:
            return {"status": "TRANSIENT", "error": f"HTTP {e.code}"}
        return {"status": "ERROR", "error": str(e)[:200]}
    except (httpx.TransportError, TimeoutError) as e:
        return {"status": "TRANSIENT", "error": type(e).__name__}


def _default_limit(model: str) -> int:
    kind = classify(model)
    if kind and kind[0] == "flash-lite":
        return config.SCOUT_DEFAULT_LIMIT_FLASH_LITE
    return config.SCOUT_DEFAULT_LIMIT_OTHER


def merge_learned_limits(
    previous: dict[str, dict] | None, observed: dict[str, int], quota_day: str
) -> dict[str, dict]:
    """Limits learned from 429s, each with the quota day it was seen; entries older than learned_limit_days drop out."""
    learned = dict(previous or {})
    for model, limit in observed.items():
        if limit and int(limit) > 0:
            learned[model] = {"limit": int(limit), "seen_on": quota_day}
    today = datetime.strptime(quota_day, "%Y-%m-%d").date()
    keep_days = config.SCOUT_LEARNED_LIMIT_DAYS
    fresh: dict[str, dict] = {}
    for model, entry in learned.items():
        try:
            seen = datetime.strptime(str(entry["seen_on"]), "%Y-%m-%d").date()
            if (today - seen).days <= keep_days and int(entry["limit"]) > 0:
                fresh[model] = {"limit": int(entry["limit"]), "seen_on": str(entry["seen_on"])}
        except (KeyError, TypeError, ValueError):
            continue
    return fresh


def no_free_tier(model: str, official: dict | None) -> bool:
    """True if Google's published limits list `model` with no free-tier access (no daily limit, or 0)."""
    per_day = (official or {}).get("per_day") or {}
    return model in per_day and not per_day[model]


def build_roster(
    probes: dict[str, dict[str, Any]],
    previous: dict | None,
    learned: dict[str, dict],
    quota_day: str,
    unranked: list[str] | None = None,
    official: dict | None = None,
) -> dict | None:
    """Rank the models that answered into tiers. None if no Flash-Lite model works (routing needs tier_3_wide).

    Daily limits, best source first: Google's published limit (`official`, from quota_limits), a limit
    learned from a 429 in the last learned_limit_days, config.toml, then the family default.
    """
    prev_models = {m for models in ((previous or {}).get("tiers") or {}).values() for m in models}
    configured = {m for models in config.GEMINI_TIERS.values() for m in models}
    working = {m for m, r in probes.items() if r["status"] == "OK"}
    # A model that is only temporarily unavailable (5xx, timeout: common at peak hours) keeps its place
    # if it worked yesterday or config.toml lists it; runtime routing still skips it while it fails.
    working |= {m for m, r in probes.items() if r["status"] == "TRANSIENT" and m in prev_models | configured}

    def newest_first(family: str) -> list[str]:
        found = [(classify(m)[1], m) for m in working if (classify(m) or ("",))[0] == family]
        return [m for _, m in sorted(found, reverse=True)]

    flash = newest_first("flash")
    tiers = {
        "tier_0": [m for m in config.SCOUT_TOP_PREFERENCE if m in working],
        "tier_1": flash[:1],
        "tier_2": flash[1:],
        "tier_3_wide": newest_first("flash-lite"),
    }
    if not tiers["tier_3_wide"]:
        return None

    named = [m for key in model_roster.TIER_KEYS for m in tiers[key]]
    google_day = (official or {}).get("per_day") or {}
    limits: dict[str, int] = {}
    sources: dict[str, str] = {}
    for model in named:
        published = google_day.get(model)
        if published == quota_limits.UNLIMITED:
            limits[model], sources[model] = UNLIMITED_DAILY_BUDGET, "google"
        elif published is not None and published > 0:
            limits[model], sources[model] = published, "google"
        elif model in learned:
            limits[model], sources[model] = learned[model]["limit"], "learned"
        elif model in config.GEMINI_MODEL_LIMITS:
            limits[model], sources[model] = config.GEMINI_MODEL_LIMITS[model], "config"
        else:
            limits[model], sources[model] = _default_limit(model), "default"
    google_minute = (official or {}).get("per_minute") or {}

    return {
        "quota_day": quota_day,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tiers": tiers,
        "limits": limits,
        "limit_sources": sources,
        # Google's requests-per-minute limits, for information: calls run one at a time and a short
        # per-minute 429 is waited out and retried (agents._generate).
        "per_minute_limits": {m: google_minute[m] for m in named if google_minute.get(m) is not None},
        "learned_limits": learned,
        "probes": {m: r["status"] for m, r in sorted(probes.items())},
        # Names Google answers with another model: never ranked, so one model isn't counted twice.
        "redirects": {m: r["served_by"] for m, r in sorted(probes.items()) if r["status"] == "REDIRECTED"},
        "added": sorted(set(named) - prev_models),
        "removed": sorted(prev_models - set(named)),
        "unranked_available": sorted(unranked or []),
    }


def _observed_limits_on_disk() -> dict[str, int]:
    """Limits learned from 429s in the quota state file (read raw, before the new day resets it)."""
    try:
        with open(config.QUOTA_STATE_FILE, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return {str(k): int(v) for k, v in dict(raw.get("observed_limits", {})).items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


def _minutes_since_reset(now_utc: datetime) -> float:
    local = now_utc.astimezone(ZoneInfo(config.QUOTA_RESET_TIMEZONE))
    midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
    return (local - midnight) / timedelta(minutes=1)


def run_scout(now_utc: datetime | None = None, client: Any = None) -> dict | None:
    """Probe, rank and write the roster now. Returns the new roster, or None (previous roster kept)."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    day = quota_day_key(now)
    if client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            logging.error("Model scout: GEMINI_API_KEY is not set")
            return None
        client = agents.make_client(api_key)

    previous = model_roster.read_roster()
    observed = _observed_limits_on_disk()
    listed = agents.list_generate_models(client)
    candidates = candidate_models(listed)
    official = quota_limits.read_free_tier_limits()

    probes: dict[str, dict[str, Any]] = {}
    for model in candidates:
        # Google says this key gets no free requests on it: don't spend a probe finding that out.
        probes[model] = {"status": "NO_FREE_TIER"} if no_free_tier(model, official) else probe(client, model)
    # Second chance for temporary failures, after the other probes have given the service a moment.
    for model in [m for m, r in probes.items() if r["status"] == "TRANSIENT"]:
        probes[model] = probe(client, model)
    for model, result in probes.items():
        if result.get("observed_limit"):
            observed[model] = int(result["observed_limit"])

    learned = merge_learned_limits((previous or {}).get("learned_limits"), observed, day)
    roster = build_roster(probes, previous, learned, day, unranked_models(listed), official)

    report = {
        "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "quota_day": day,
        "probes": {m: r["status"] for m, r in sorted(probes.items())},
        "limits_from_google": official is not None,
        "applied": roster is not None,
    }
    if roster is None:
        logging.error("Model scout: no Flash-Lite model answered; keeping the previous roster")
        storage.append_model_scout_report(report)
        return None

    storage.write_json_atomic(model_roster.roster_path(), roster)
    report.update({k: roster[k] for k in ("tiers", "limits", "limit_sources", "redirects", "added", "removed", "unranked_available")})
    storage.append_model_scout_report(report)

    # The probes used real quota: count them so routing doesn't overspend today.
    coordinator = QuotaCoordinator()
    for model, result in probes.items():
        if result["status"] != "NO_FREE_TIER":
            coordinator.record_call(model, now)
    return roster


def ensure_today(now_utc: datetime | None = None) -> None:
    """Run the scout if it hasn't run this quota day and the reset was at least SCOUT_DELAY_MINUTES ago.

    Never raises: a failed scout leaves the previous roster in use and the run carries on.
    """
    if not config.SCOUT_ENABLED:
        return
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    current = model_roster.read_roster()
    if current is not None and current.get("quota_day") == quota_day_key(now):
        return
    if _minutes_since_reset(now) < SCOUT_DELAY_MINUTES:
        return
    try:
        with console.status("[bold cyan]Daily model scout: checking which Gemini models answer today...[/bold cyan]", spinner="dots"):
            roster = run_scout(now)
        if roster is not None:
            render_roster(roster)
    except Exception as e:  # noqa: BLE001 - see docstring
        logging.error("Model scout failed; keeping the previous roster", exc_info=e)
        console.print(f"[yellow]Model scout failed ({type(e).__name__}); keeping the previous model roster.[/yellow]")


def render_roster(roster: dict) -> None:
    """Short console summary of a roster."""
    lines = [f"[bold]Model roster for quota day {roster['quota_day']}[/bold]"]
    for key in model_roster.TIER_KEYS:
        sources = roster.get("limit_sources") or {}
        models = ", ".join(
            f"{m} ({roster['limits'][m]}/day{', from Google' if sources.get(m) == 'google' else ''})"
            for m in roster["tiers"][key]
        ) or "-"
        lines.append(f"  {key}: {models}")
    if roster.get("added"):
        lines.append(f"  [green]added:[/green] {', '.join(roster['added'])}")
    if roster.get("removed"):
        lines.append(f"  [red]removed:[/red] {', '.join(roster['removed'])}")
    skipped = sorted(m for m, status in (roster.get("probes") or {}).items() if status == "NO_FREE_TIER")
    if skipped:
        lines.append(f"  [dim]no free tier on this key (Google's limits, not probed):[/dim] {', '.join(skipped)}")
    if roster.get("redirects"):
        lines.append(
            "  [yellow]answered by another model (not used):[/yellow] "
            + ", ".join(f"{m} -> {t}" for m, t in roster["redirects"].items())
        )
    if roster.get("unranked_available"):
        lines.append(
            "  [yellow]available but unranked (add to \\[model_scout] top_preference to use):[/yellow] "
            + ", ".join(roster["unranked_available"])
        )
    console.print("\n".join(lines))
