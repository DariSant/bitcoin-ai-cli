"""Healthchecks.io dead-man's-switch heartbeat client for scheduled `run` cycles."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

import httpx

HEALTHCHECKS_ENV = "HEALTHCHECKS_PING_URL"
DEFAULT_TIMEOUT_SECONDS = 5.0
MAX_BODY_CHARS = 10_000

PingKind = Literal["start", "success", "fail"]


def _resolve_url(url: str | None) -> str | None:
    raw = (url if url is not None else os.getenv(HEALTHCHECKS_ENV, "")).strip()
    if not raw:
        return None
    if not raw.startswith(("http://", "https://")):
        logging.warning("Healthchecks ping URL ignored: must start with http:// or https://")
        return None
    return raw.rstrip("/")


def ping(
    kind: PingKind = "success",
    body: str = "",
    *,
    url: str | None = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    client: httpx.Client | None = None,
) -> bool:
    """Send a start/success/fail ping to Healthchecks.io; never raises or logs the secret URL."""
    base = _resolve_url(url)
    if base is None:
        return False

    endpoint = base if kind == "success" else f"{base}/{kind}"
    payload = body[:MAX_BODY_CHARS].encode("utf-8")
    headers = {"Content-Type": "text/plain; charset=utf-8"}

    try:
        if client is not None:
            resp = client.post(endpoint, content=payload, headers=headers)
        else:
            with httpx.Client(timeout=timeout) as temp_client:
                resp = temp_client.post(endpoint, content=payload, headers=headers)
    except (httpx.HTTPError, OSError) as exc:
        logging.warning("Healthchecks %s ping failed (%s)", kind, type(exc).__name__)
        return False

    if 200 <= resp.status_code < 300:
        return True
    logging.warning("Healthchecks %s ping returned HTTP %s", kind, resp.status_code)
    return False


def format_cycle_summary(last_run: dict[str, Any] | None) -> str:
    """Build a short plain-text cycle summary from `last_run.json` for ping logs."""
    if not isinstance(last_run, dict):
        return ""

    lines = [
        f"status={last_run.get('status', 'UNKNOWN')} "
        f"symbol={last_run.get('symbol', '-')} "
        f"window={last_run.get('quota_window', '-')}"
    ]

    strategies = last_run.get("strategies")
    if isinstance(strategies, dict):
        for name, info in strategies.items():
            if not isinstance(info, dict):
                continue
            action = info.get("action", "-")
            verdict = info.get("verdict")
            detail = f"{action} ({verdict})" if verdict else str(action)
            if info.get("rejection_reason"):
                detail += f" [{info['rejection_reason']}]"
            lines.append(f"{name}: {detail}")

    if last_run.get("error"):
        lines.append(f"error: {last_run['error']}")

    return "\n".join(lines)
