"""Reading Google's published free-tier Gemini limits (btc_cli/quota_limits.py); no network."""

from btc_cli import quota_limits

# Shape of the real Service Usage answer (2026-12-04), trimmed.
METRICS = [
    {
        "metric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
        "consumerQuotaLimits": [
            {"unit": "1/d/{project}/{model}", "quotaBuckets": [
                {"effectiveLimit": "-1"},  # no model dimension: ignored
                {"dimensions": {"model": "gemini-4-hydrogen"}, "effectiveLimit": "20"},
                {"dimensions": {"model": "gemini-3.5-flash-lite"}, "effectiveLimit": "500"},
                {"dimensions": {"model": "gemini-4-carbon"}},  # no limit: no free tier
                {"dimensions": {"model": "gemini-eap"}, "effectiveLimit": "-1"},
            ]},
            {"unit": "1/min/{project}/{model}", "quotaBuckets": [
                {"dimensions": {"model": "gemini-4-hydrogen"}, "effectiveLimit": "5"},
            ]},
            {"unit": "1/d/{project}/{user}/{model}", "quotaBuckets": [
                {"dimensions": {"model": "gemini-4-hydrogen"}, "effectiveLimit": "999"},
            ]},
        ],
    },
    {
        "metric": "generativelanguage.googleapis.com/embed_content_free_tier_requests",
        "consumerQuotaLimits": [{"unit": "1/d/{project}/{model}", "quotaBuckets": [
            {"dimensions": {"model": "gemini-embedding-2"}, "effectiveLimit": "1000"},
        ]}],
    },
]


def test_free_tier_request_limits_are_read_per_model():
    limits = quota_limits.parse_free_tier_limits(METRICS)

    assert limits["per_day"] == {
        "gemini-4-hydrogen": 20,
        "gemini-3.5-flash-lite": 500,
        "gemini-4-carbon": None,
        "gemini-eap": quota_limits.UNLIMITED,
    }
    assert limits["per_minute"] == {"gemini-4-hydrogen": 5}


def test_without_a_key_file_nothing_is_read(monkeypatch):
    monkeypatch.delenv(quota_limits.KEY_FILE_ENV, raising=False)
    assert quota_limits.read_free_tier_limits() is None


def test_an_unreadable_key_file_never_raises(tmp_path):
    bad = tmp_path / "key.json"
    bad.write_text("{not json", encoding="utf-8")
    assert quota_limits.read_free_tier_limits(bad) is None
