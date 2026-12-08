"""Can the Gemini API's per-model daily limits be read programmatically? (experiment, 2026-12-04)

Google documents no API for Gemini rate limits; AI Studio only shows them on a web page. This
script asks the two Google Cloud APIs that hold quota data for any service, read-only, and prints
what they say about generativelanguage.googleapis.com (the Gemini API):

  1. Cloud Quotas API:   cloudquotas.googleapis.com  ... /quotaInfos
  2. Service Usage API:  serviceusage.googleapis.com ... /consumerQuotaMetrics

It needs a service-account key with read-only roles on the Google Cloud project that owns your
Gemini API key (setup steps: research/probe_cloud_quotas.md). It only reads; it changes nothing.

Usage:
  uv run python research/probe_cloud_quotas.py --key C:\\path\\to\\quota-reader.json --project <project-id>
  (add --dump to save the raw answers to research/results/cloud_quotas_<date>.json)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

import google.auth.transport.requests
from google.oauth2 import service_account

SERVICE = "generativelanguage.googleapis.com"
SCOPE = "https://www.googleapis.com/auth/cloud-platform.read-only"
REPO = Path(__file__).resolve().parent.parent


def _get_all(session, url: str, key: str) -> tuple[int, list[dict], str]:
    """GET every page of a list endpoint. Returns (HTTP status, items, error text)."""
    items: list[dict] = []
    token = None
    while True:
        params = {"pageSize": 500}
        if token:
            params["pageToken"] = token
        resp = session.get(url, params=params, timeout=30)
        if resp.status_code != 200:
            return resp.status_code, items, resp.text[:600]
        body = resp.json()
        items.extend(body.get(key, []))
        token = body.get("nextPageToken")
        if not token:
            return 200, items, ""


def _looks_daily(text: str) -> bool:
    return bool(re.search(r"per ?day|PerDay|/d\b|1/d|day", text, re.IGNORECASE))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key", required=True, type=Path, help="service-account JSON key file (keep it outside the repo)")
    parser.add_argument("--project", required=True, help="Google Cloud project ID that owns the Gemini API key")
    parser.add_argument("--dump", action="store_true", help="save raw answers to research/results/")
    args = parser.parse_args()

    if REPO in args.key.resolve().parents:
        print("Refusing to read a key file inside the repository: move it outside the repo first.")
        return 2

    creds = service_account.Credentials.from_service_account_file(str(args.key), scopes=[SCOPE])
    session = google.auth.transport.requests.AuthorizedSession(creds)
    raw: dict[str, object] = {}

    print(f"Project: {args.project}  |  service: {SERVICE}\n")

    # 1. Cloud Quotas API
    url = f"https://cloudquotas.googleapis.com/v1/projects/{args.project}/locations/global/services/{SERVICE}/quotaInfos"
    status, infos, err = _get_all(session, url, "quotaInfos")
    raw["cloudquotas"] = {"status": status, "items": infos, "error": err}
    print(f"[1] Cloud Quotas API: HTTP {status}, {len(infos)} quota entries")
    if err:
        print(f"    {err}")
    for info in infos:
        label = f"{info.get('quotaId', '?')} | {info.get('metricDisplayName') or info.get('metric', '')}"
        if not _looks_daily(json.dumps(info)):
            continue
        dims = info.get("dimensionsInfos") or []
        print(f"    {label}")
        for d in dims[:40]:
            value = (d.get("details") or {}).get("value")
            print(f"        {d.get('dimensions', {})} -> {value}")

    # 2. Service Usage API (v1beta1)
    url = f"https://serviceusage.googleapis.com/v1beta1/projects/{args.project}/services/{SERVICE}/consumerQuotaMetrics"
    status, metrics, err = _get_all(session, url, "metrics")
    raw["serviceusage"] = {"status": status, "items": metrics, "error": err}
    print(f"\n[2] Service Usage API: HTTP {status}, {len(metrics)} quota metrics")
    if err:
        print(f"    {err}")
    for metric in metrics:
        for limit in metric.get("consumerQuotaLimits") or []:
            if not _looks_daily(json.dumps(limit)):
                continue
            print(f"    {metric.get('metric')} | {limit.get('unit')}")
            for bucket in (limit.get("quotaBuckets") or [])[:40]:
                print(f"        {bucket.get('dimensions', {})} -> effective {bucket.get('effectiveLimit')}")

    if args.dump:
        out = REPO / "research" / "results" / f"cloud_quotas_{date.today().isoformat()}.json"
        out.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        print(f"\nRaw answers saved to {out.relative_to(REPO)}")

    found = any(_looks_daily(json.dumps(x)) for x in infos + metrics)
    print("\nResult:", "daily (per-day) limits found above." if found else "no per-day Gemini limits exposed by either API.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
