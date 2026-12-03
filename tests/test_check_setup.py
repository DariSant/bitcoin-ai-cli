"""check-setup: configured Gemini models still served, upgrade candidates, quota numbers recent; and quota 429 logging."""

import logging
from datetime import date
from types import SimpleNamespace

import pytest
from google.genai import errors

from btc_cli import agents, config, pipeline
from tests.conftest import FALLBACK_MODEL, PRIMARY_MODEL


ALL_TIER_MODELS = tuple(
    model
    for tier in ("tier_0", "tier_1", "tier_2", "tier_3_wide")
    for model in config.GEMINI_TIERS[tier]
)


def listed(*names: str, action: str = "generateContent") -> list[SimpleNamespace]:
    return [SimpleNamespace(name=f"models/{name}", supported_actions=[action]) for name in names]


@pytest.fixture
def served(gemini):
    """Make the fake client's model listing return the given names."""

    def serve(*names: str) -> None:
        gemini.models.list = lambda: listed(*names)

    return serve


# --- The command ---

def test_both_models_served_and_recent_limits_is_ok_without_any_ai_call(run_cli, gemini, served):
    served(*ALL_TIER_MODELS)

    out = run_cli("check-setup")

    assert out.exit_code == 0, out.output
    assert "Setup OK." in out.output
    assert "config.toml [gemini]" in out.output  # the bracket is printed, not eaten as rich markup
    assert "Warning" not in out.output
    assert gemini.calls == []  # listing only, no generation


def test_a_configured_model_that_is_gone_fails_the_check_and_is_logged(run_cli, served, caplog):
    served(*(m for m in ALL_TIER_MODELS if m != FALLBACK_MODEL))

    with caplog.at_level(logging.ERROR):
        out = run_cli("check-setup")

    assert out.exit_code == 1, out.output
    assert f"The fallback model {FALLBACK_MODEL} is no longer served" in out.output
    assert "Wide-fallback tier_3_wide model" in out.output
    assert "Setup OK." not in out.output
    assert "no longer served" in caplog.text


def test_newer_stable_models_are_reported_as_candidates_but_dont_fail(run_cli, served, monkeypatch):
    monkeypatch.setattr(config, "PRIMARY_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setattr(config, "FALLBACK_MODEL", "gemini-3.1-flash-lite")
    served(*ALL_TIER_MODELS, "gemini-3.9-flash-lite", "gemini-flash-lite-latest", "gemini-4.0-flash-lite-preview")

    out = run_cli("check-setup")

    assert out.exit_code == 0, out.output
    assert "Newer primary candidates: gemini-3.9-flash-lite." in out.output
    assert "latest" not in out.output.split("Warning", 1)[1]
    assert "preview" not in out.output


def test_stale_quota_numbers_give_a_warning(run_cli, served, monkeypatch):
    served(*ALL_TIER_MODELS)
    monkeypatch.setattr(config, "LIMITS_CHECKED_ON", date(2020, 1, 1))

    out = run_cli("check-setup")

    assert out.exit_code == 0, out.output
    assert "The quota numbers were checked" in out.output
    assert "AI Studio" in out.output


def test_stale_activity_gate_date_gives_a_warning(run_cli, served, monkeypatch):
    served(*ALL_TIER_MODELS)
    monkeypatch.setattr(config, "ACTIVITY_GATE_CHECKED_ON", date(2020, 1, 1))

    out = run_cli("check-setup")

    assert out.exit_code == 0, out.output
    assert "The Activity Gate thresholds were checked" in out.output
    assert "[activity_gate]" in out.output


def test_missing_upper_tier_model_warns_without_failing_when_wide_fallback_is_up(run_cli, served):
    served(*(m for m in ALL_TIER_MODELS if m != "gemini-4-hydrogen"))

    out = run_cli("check-setup")

    assert out.exit_code == 0, out.output
    assert "tier_0 model gemini-4-hydrogen is no longer served" in out.output
    assert "Setup OK." in out.output


def test_unassigned_new_text_model_is_surfaced_as_warning(run_cli, served):
    served(*ALL_TIER_MODELS, "gemini-4.1-flash", "gemini-2.5-flash-preview-image")

    out = run_cli("check-setup")

    assert out.exit_code == 0, out.output
    assert "Unassigned Gemini text models available: gemini-4.1-flash." in out.output
    assert "preview-image" not in out.output


def test_a_missing_api_key_fails(run_cli, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")

    out = run_cli("check-setup")

    assert out.exit_code == 1
    assert "GEMINI_API_KEY is not set" in out.output


def test_a_listing_error_fails_with_a_short_message(run_cli, gemini):
    def refuse() -> list:
        raise errors.ServerError(503, {"error": {"code": 503, "message": "overloaded", "status": "UNAVAILABLE"}})

    gemini.models.list = refuse

    out = run_cli("check-setup")

    assert out.exit_code == 1
    assert "Could not list Gemini models: ServerError" in out.output
    assert "Traceback" not in out.output


def test_models_that_cannot_generate_are_not_counted_as_served(gemini, served):
    gemini.models.list = lambda: listed(PRIMARY_MODEL) + listed(FALLBACK_MODEL, action="embedContent")

    assert agents.list_generate_models(gemini) == [PRIMARY_MODEL]


def test_non_text_image_translation_and_tts_models_are_bypassed(gemini):
    gemini.models.list = lambda: listed(
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-preview-image",
        "nano-banana-2",
        "gemini-3.5-live-translate",
        "gemini-3.8-flash-tts",
        "gemini-3.5-transcribe",
        "gemini-embedding-2",
        "gemini-2.5-flash-native-audio-dialog",
        "gemma-4-31b-it",
    )

    assert agents.list_generate_models(gemini) == [
        "gemini-3.5-flash-lite",
        "gemini-3.8-flash",
        "gemini-4-hydrogen",
    ]


# --- Pure helpers ---

@pytest.mark.parametrize(
    ("current", "expected"),
    [
        ("gemini-3.1-flash-lite", ["gemini-3.10-flash-lite", "gemini-3.5-flash-lite"]),  # numeric, not text, order
        ("gemini-2.5-flash", ["gemini-3.8-flash"]),  # same family only
        ("gemini-flash-latest", []),  # an alias has no version to compare
    ],
)
def test_upgrade_candidates(current, expected):
    available = [
        "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.10-flash-lite", "gemini-2.5-flash", "gemini-3.8-flash",
        "gemini-3.9-flash-preview", "gemini-flash-latest", "gemini-4-hydrogen", "gemini-3.8-flash-tts",
    ]
    assert agents.upgrade_candidates(available, current) == expected


def test_upgrade_candidates_skip_models_already_configured():
    available = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    assert agents.upgrade_candidates(available, "gemini-3.1-flash-lite", exclude=["gemini-3.5-flash-lite"]) == []


def test_limits_age_days():
    assert pipeline.limits_age_days(date(2026, 11, 23), date(2026, 12, 24)) == 31


# --- Quota 429s: the limit Google reports is logged ---

def quota_error(quota_id: str, value: str, retry_delay: str = "3600s") -> errors.ClientError:
    return errors.ClientError(429, {"error": {
        "code": 429, "message": "quota exceeded", "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
                {"quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests", "quotaId": quota_id, "quotaValue": value},
            ]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay},
        ],
    }})


def test_quota_violations_are_found_in_the_error_details():
    error = quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "20")
    assert agents.quota_violations(error.details) == [{
        "quotaMetric": "generativelanguage.googleapis.com/generate_content_free_tier_requests",
        "quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier",
        "quotaValue": "20",
    }]
    assert agents.quota_violations({"error": {"details": []}}) == []


def test_a_daily_limit_that_differs_from_config_is_logged(gemini, caplog):
    gemini.script = [quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "250"), "answer"]

    with caplog.at_level(logging.ERROR):
        assert agents.query_llm_with_fallback(gemini, "prompt", None, "agent_test") == ("answer", FALLBACK_MODEL)

    assert f"{PRIMARY_MODEL} hit Gemini quota GenerateRequestsPerDayPerProjectPerModel-FreeTier (limit 250)" in caplog.text
    assert f"config.toml [gemini_quota] says {config.PRIMARY_DAILY_LIMIT}" in caplog.text


def test_a_daily_limit_that_matches_config_is_logged_without_the_warning(gemini, caplog):
    gemini.script = [quota_error("GenerateRequestsPerDayPerProjectPerModel-FreeTier", str(config.PRIMARY_DAILY_LIMIT)), "answer"]

    with caplog.at_level(logging.ERROR):
        agents.query_llm_with_fallback(gemini, "prompt", None, "agent_test")

    assert "hit Gemini quota" in caplog.text
    assert "says" not in caplog.text


def test_a_per_minute_quota_is_logged_and_still_retried(gemini, caplog):
    gemini.script = [quota_error("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "15", retry_delay="7s"), "answer"]

    with caplog.at_level(logging.ERROR):
        assert agents.query_llm_with_fallback(gemini, "prompt", None, "agent_test") == ("answer", PRIMARY_MODEL)

    assert gemini.sleeps == [7.0]
    assert "PerMinute" in caplog.text and "says" not in caplog.text
