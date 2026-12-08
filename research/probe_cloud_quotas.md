# Can the bot read its Gemini daily limits automatically? Setup for the test

Google documents no API for Gemini rate limits. Two Google Cloud APIs hold quota data for every
service, though, and may include the Gemini API. `research/probe_cloud_quotas.py` asks both, read-only.
This page is the one-time setup it needs, about 10 minutes in the Google Cloud console.

## 1. Find the project behind your API key

1. Open AI Studio, go to **API keys**, and look at the **Project** column next to the key the bot uses.
2. Click the project and copy its **Project ID** (looks like `gen-lang-client-0123456789`, not the display name).

## 2. Turn on the two read APIs for that project

In <https://console.cloud.google.com>, select that project, then **APIs & Services → Library**, and enable:

- **Cloud Quotas API** (`cloudquotas.googleapis.com`)
- **Service Usage API** (`serviceusage.googleapis.com`), which may already be on

Both are free. They don't change your Gemini quota.

## 3. Create a read-only service account

1. **IAM & Admin → Service Accounts → Create service account**. Name: `quota-reader`.
2. Grant it these two roles, both read-only:
   - **Cloud Quotas Viewer** (`roles/cloudquotas.viewer`)
   - **Service Usage Viewer** (`roles/serviceusage.serviceUsageViewer`)
3. Open the new account, then **Keys → Add key → Create new key → JSON**. A file downloads.
4. Move it **outside the repository**, e.g. `C:\Users\dsant\.config\btc-cli\quota-reader.json`.
   - Never paste its contents into a chat, and never commit it. The script refuses a key file inside the repo.
   - It can only read quota settings, but treat it like a password anyway.

## 4. Run the test

```powershell
uv run python research/probe_cloud_quotas.py --key C:\Users\dsant\.config\btc-cli\quota-reader.json --project <project-id> --dump
```

The script prints any per-day limits it finds for the Gemini API. With `--dump`, it also saves the raw answers to
`research/results/cloud_quotas_<date>.json`, so Claude can read them.

## Result (2026-12-04)

The **Service Usage API** answered with every model's free-tier limits: metric
`generate_content_free_tier_requests`, per day and per minute, per model.

- Flash models and gemini-4-hydrogen: 20/day and 5/min.
- Flash-Lite: 500/day and 15/min.
- No free tier: gemini-4-carbon / neon / argon, gemini-2.5-pro and the 3.x Pro models.

The Cloud Quotas API refused the read-only token this script asks for. It isn't needed.

The daily model scout now reads these limits when `GEMINI_QUOTA_KEY_FILE` is set
(`btc_cli/quota_limits.py`). That still needs the service account, so keep it.

## What the result means

- **Per-model daily limits found:** the daily model scout can read real limits each day instead of guessing.
  On Oracle, the key file would live in `/etc/btc-cli/` with mode 600.
- **Nothing, or no per-model numbers:** these APIs don't expose free-tier Gemini limits. The bot keeps learning
  limits from quota errors (429), and `config.toml` stays the fallback. You can then delete the service account.
