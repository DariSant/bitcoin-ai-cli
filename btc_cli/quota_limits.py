"""Google's own free-tier Gemini limits per model, read from the Service Usage API (optional).

Google publishes the free-tier request limits of every Gemini model as quota buckets of the metric
`generate_content_free_tier_requests` on the Google Cloud project that owns the API key
(confirmed 2026-12-04, research/probe_cloud_quotas.md). Reading them needs a service-account key with
read-only access to that project; the API key itself can't read them.

Set GEMINI_QUOTA_KEY_FILE in .env to the service-account JSON file (kept outside the repo) to turn
this on. GEMINI_QUOTA_PROJECT is optional: by default the key file's own project is used.
Without them, nothing here runs and the scout uses learned and config.toml limits, as before.

Limit values: a number of requests; UNLIMITED (Google's -1); None = no free tier for that model.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

METRIC = "generativelanguage.googleapis.com/generate_content_free_tier_requests"
SERVICE = "generativelanguage.googleapis.com"
SCOPE = "https://www.googleapis.com/auth/cloud-platform.read-only"
UNLIMITED = -1
TIMEOUT_SECONDS = 20

KEY_FILE_ENV = "GEMINI_QUOTA_KEY_FILE"
PROJECT_ENV = "GEMINI_QUOTA_PROJECT"


def configured_key_file() -> Path | None:
    """The service-account key file from .env, or None if not set."""
    value = os.getenv(KEY_FILE_ENV, "").strip()
    return Path(value) if value else None


def _as_limit(value: Any) -> int | None:
    """effectiveLimit as an int (the API sends int64 as a string); None if missing or not a number."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def parse_free_tier_limits(metrics: list[dict]) -> dict[str, dict[str, int | None]]:
    """{"per_day": {model: limit}, "per_minute": {model: limit}} from consumerQuotaMetrics.

    Only buckets with a model dimension are kept. A bucket without effectiveLimit means the model has
    no free tier (None).
    """
    found: dict[str, dict[str, int | None]] = {"per_day": {}, "per_minute": {}}
    for metric in metrics:
        if metric.get("metric") != METRIC:
            continue
        for limit in metric.get("consumerQuotaLimits") or []:
            unit = str(limit.get("unit", ""))
            if "{model}" not in unit or "{user}" in unit:
                continue
            if unit.startswith("1/d/"):
                period = "per_day"
            elif unit.startswith("1/min/"):
                period = "per_minute"
            else:
                continue
            for bucket in limit.get("quotaBuckets") or []:
                model = (bucket.get("dimensions") or {}).get("model")
                if model:
                    found[period][str(model)] = _as_limit(bucket.get("effectiveLimit"))
    return found


def _project_for(key_file: Path) -> str | None:
    project = os.getenv(PROJECT_ENV, "").strip()
    if project:
        return project
    with open(key_file, "r", encoding="utf-8") as f:
        return json.load(f).get("project_id")


def read_free_tier_limits(key_file: Path | None = None) -> dict[str, dict[str, int | None]] | None:
    """Google's free-tier limits per model, or None if not configured or not readable.

    Never raises: any failure is logged (never the key's contents) and the caller keeps its own limits.
    """
    key_file = key_file or configured_key_file()
    if key_file is None:
        return None
    try:
        import google.auth.transport.requests
        from google.oauth2 import service_account

        project = _project_for(key_file)
        if not project:
            logging.error(f"Quota limits: no project ID (set {PROJECT_ENV} or use a service-account key file)")
            return None
        creds = service_account.Credentials.from_service_account_file(str(key_file), scopes=[SCOPE])
        session = google.auth.transport.requests.AuthorizedSession(creds)
        url = f"https://serviceusage.googleapis.com/v1beta1/projects/{project}/services/{SERVICE}/consumerQuotaMetrics"
        metrics: list[dict] = []
        page_token = None
        while True:
            params: dict[str, Any] = {"pageSize": 500}
            if page_token:
                params["pageToken"] = page_token
            resp = session.get(url, params=params, timeout=TIMEOUT_SECONDS)
            if resp.status_code != 200:
                logging.error(f"Quota limits: Service Usage API answered HTTP {resp.status_code}: {resp.text[:300]}")
                return None
            body = resp.json()
            metrics.extend(body.get("metrics", []))
            page_token = body.get("nextPageToken")
            if not page_token:
                break
        limits = parse_free_tier_limits(metrics)
        if not limits["per_day"]:
            logging.error("Quota limits: the answer held no per-model daily limits for the Gemini API")
            return None
        return limits
    except Exception as e:  # noqa: BLE001 - see docstring
        logging.error(f"Quota limits: could not read Google's limits ({type(e).__name__}: {e})")
        return None
