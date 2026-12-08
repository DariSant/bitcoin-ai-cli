"""Daily model scout: probing, ranking, roster file, routing switch-over and once-a-day scheduling."""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from google.genai import errors

from btc_cli import agents, config, model_roster, model_scout, quota_router
from btc_cli.quota_router import QuotaCoordinator, build_daily_chart


def _api_error(code: int) -> errors.APIError:
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "message": f"error {code}", "status": "X"}})


class FakeModels:
    """Answers per model: "ok", or an HTTP code to fail with. Records every probe."""

    def __init__(self, outcomes: dict[str, object]) -> None:
        self.outcomes = outcomes
        self.calls: list[str] = []

    def generate_content(self, model, contents, config=None):
        self.calls.append(model)
        outcome = self.outcomes.get(model, 404)
        if outcome == "ok":
            return SimpleNamespace(text="OK", model_version=model)
        if isinstance(outcome, str) and outcome.startswith("served:"):
            return SimpleNamespace(text="OK", model_version=outcome.removeprefix("served:"))
        raise _api_error(int(outcome))


def fake_client(outcomes: dict[str, object]) -> SimpleNamespace:
    return SimpleNamespace(models=FakeModels(outcomes))


LISTED = [
    "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash",
    "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen", "gemini-4-argon", "gemini-2.5-pro",
]


@pytest.fixture
def listed(monkeypatch):
    monkeypatch.setattr(agents, "list_generate_models", lambda client: list(LISTED))
    monkeypatch.setattr(config, "SCOUT_ENABLED", True)
    return LISTED


def _peak(hour_utc: int = 14, minute: int = 0) -> datetime:
    return datetime(2026, 12, 3, hour_utc, minute, tzinfo=timezone.utc)


def test_classify_ranks_versions_and_recognises_codenames():
    assert model_scout.classify("gemini-3.8-flash") == ("flash", (3, 8))
    assert model_scout.classify("gemini-3.10-flash-lite") == ("flash-lite", (3, 10))
    assert model_scout.classify("gemini-4-hydrogen") == ("codename", (4,))
    assert model_scout.classify("gemini-3.5-flash-preview-05") is None


def test_working_models_are_ranked_newest_first_and_dead_ones_dropped(listed):
    client = fake_client({
        "gemini-3.8-flash": "ok", "gemini-3.7-flash": "ok", "gemini-3.6-flash": 503, "gemini-3.5-flash": "ok",
        "gemini-3.5-flash-lite": "ok", "gemini-3.1-flash-lite": "ok",
        "gemini-4-hydrogen": "ok", "gemini-4-carbon": 429, "gemini-4-neon": 429,
        "gemini-2.5-flash": 404,
    })

    roster = model_scout.run_scout(_peak(), client=client)

    assert roster["tiers"] == {
        "tier_0": ["gemini-4-hydrogen"],
        "tier_1": ["gemini-3.8-flash"],
        "tier_2": ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash"],  # 3.6 answered 503 but config.toml lists it
        "tier_3_wide": ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"],
    }
    # Known limits come from config.toml; a new model gets the family default.
    assert roster["limits"]["gemini-4-hydrogen"] == config.GEMINI_MODEL_LIMITS["gemini-4-hydrogen"]
    assert roster["limits"]["gemini-3.7-flash"] == config.SCOUT_DEFAULT_LIMIT_OTHER
    # Codename / Pro models not in top_preference are reported, never used on their own.
    assert roster["unranked_available"] == ["gemini-2.5-pro", "gemini-4-argon"]
    assert roster["probes"]["gemini-4-carbon"] == "NO_QUOTA"  # paid-only on this key: excluded
    assert "gemini-4-argon" not in client.models.calls  # unranked codenames aren't even probed
    assert model_roster.read_roster() == roster
    report = json.loads((config.LOGS_DIR / "model_scout.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert report["applied"] is True


def test_a_temporarily_failing_model_keeps_its_place_if_it_worked_yesterday(listed):
    everything_ok = {m: "ok" for m in LISTED}
    model_scout.run_scout(datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc), client=fake_client(everything_ok))

    today = dict(everything_ok, **{"gemini-3.6-flash": 503})
    roster = model_scout.run_scout(_peak(), client=fake_client(today))

    assert "gemini-3.6-flash" in roster["tiers"]["tier_2"]


def test_no_working_flash_lite_keeps_the_previous_roster(listed):
    first = model_scout.run_scout(datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc), client=fake_client({m: "ok" for m in LISTED}))

    assert model_scout.run_scout(_peak(), client=fake_client({"gemini-3.8-flash": "ok"})) is None
    assert model_roster.read_roster() == first


def test_a_refused_key_aborts_the_scout(listed):
    with pytest.raises(model_scout.ScoutAuthError):
        model_scout.run_scout(_peak(), client=fake_client({m: 403 for m in LISTED}))


def test_learned_limits_override_config_and_expire():
    learned = model_scout.merge_learned_limits(
        {"gemini-4-hydrogen": {"limit": 15, "seen_on": "2026-11-20"}},  # 13 days old: dropped
        {"gemini-3.8-flash": 25},
        "2026-12-03",
    )
    assert learned == {"gemini-3.8-flash": {"limit": 25, "seen_on": "2026-12-03"}}

    probes = {m: {"status": "OK"} for m in ("gemini-3.8-flash", "gemini-3.5-flash-lite")}
    roster = model_scout.build_roster(probes, None, learned, "2026-12-03")
    assert roster["limits"]["gemini-3.8-flash"] == 25


def test_routing_follows_the_roster_and_rebuilds_todays_chart_when_it_changes(listed, tmp_path):
    coord = QuotaCoordinator(tmp_path / "quota_state.json")
    now = _peak()
    assert coord.select_model("subagent_technical", now) == "gemini-3.6-flash"  # config.toml tiers
    coord.record_call("gemini-3.6-flash", now)

    model_scout.run_scout(now, client=fake_client({m: "ok" for m in LISTED}))
    coord = QuotaCoordinator(tmp_path / "quota_state.json")

    # tier_2 now holds 3.7 / 3.6 / 3.5 flash: the core-peak subagents get one of them.
    assert coord.select_model("subagent_technical", now) in ("gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash")
    assert quota_router.model_tier("gemini-3.7-flash") == "tier_2"
    assert coord.daily_plan_summary(now)["models"]["gemini-3.6-flash"]["used"] >= 1  # usage kept


def test_auto_apply_off_reports_but_routing_keeps_config(listed, monkeypatch):
    monkeypatch.setattr(config, "SCOUT_AUTO_APPLY", False)
    model_scout.run_scout(_peak(), client=fake_client({m: "ok" for m in LISTED}))

    assert model_roster.read_roster() is not None
    assert model_roster.active_tiers() == config.GEMINI_TIERS
    assert build_daily_chart()["14:00"]["orchestrator_greedy"] == "gemini-4-hydrogen"


def test_ensure_today_runs_once_per_quota_day_and_waits_for_the_reset(listed, monkeypatch, gemini):
    runs = []
    monkeypatch.setattr(model_scout, "run_scout", lambda now: runs.append(now) or None)

    # 08:02 UTC = 00:02 Pacific: too soon after the reset.
    model_scout.ensure_today(datetime(2026, 12, 3, 8, 2, tzinfo=timezone.utc))
    assert runs == []
    model_scout.ensure_today(datetime(2026, 12, 3, 8, 30, tzinfo=timezone.utc))
    assert len(runs) == 1

    # Once today's roster exists, later cycles skip the scout.
    roster = model_scout.build_roster({"gemini-3.5-flash-lite": {"status": "OK"}}, None, {}, "2026-12-03")
    model_roster.roster_path().write_text(json.dumps(roster), encoding="utf-8")
    model_scout.ensure_today(datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc))
    assert len(runs) == 1


def test_a_crashing_scout_never_stops_the_run(listed, monkeypatch):
    def boom(now):
        raise RuntimeError("network down")

    monkeypatch.setattr(model_scout, "run_scout", boom)
    model_scout.ensure_today(_peak())  # no exception


def test_an_invalid_roster_file_is_ignored(listed):
    model_roster.roster_path().write_text(json.dumps({"tiers": {"tier_3_wide": []}, "limits": {}}), encoding="utf-8")
    assert model_roster.active_tiers() == config.GEMINI_TIERS


def test_a_configured_model_failing_temporarily_is_retried_and_kept(listed):
    # Real case 2026-12-04 at peak: hydrogen and 3.8 flash answered 5xx on the first scout of the day.
    outcomes = {m: "ok" for m in LISTED}
    outcomes.update({"gemini-4-hydrogen": 503, "gemini-3.8-flash": 503, "gemini-3.7-flash": 503})
    client = fake_client(outcomes)

    roster = model_scout.run_scout(_peak(), client=client)

    assert client.models.calls.count("gemini-4-hydrogen") == 2  # probed again after the others
    assert roster["tiers"]["tier_0"] == ["gemini-4-hydrogen"]  # configured: kept
    assert roster["tiers"]["tier_1"] == ["gemini-3.8-flash"]  # configured: kept
    assert "gemini-3.7-flash" not in roster["tiers"]["tier_2"]  # new and never seen working: not trusted yet


def test_a_name_google_answers_with_another_model_is_not_ranked(listed):
    # Real case 2026-12-04: requests to gemini-3.7-flash were answered by gemini-3.8-flash.
    outcomes = {m: "ok" for m in LISTED}
    outcomes["gemini-3.7-flash"] = "served:gemini-3.8-flash"
    outcomes["gemini-3.5-flash-lite"] = "served:gemini-3.5-flash-lite-001"  # a version suffix is the same model

    roster = model_scout.run_scout(_peak(), client=fake_client(outcomes))

    assert "gemini-3.7-flash" not in [m for models in roster["tiers"].values() for m in models]
    assert roster["redirects"] == {"gemini-3.7-flash": "gemini-3.8-flash"}
    assert roster["tiers"]["tier_1"] == ["gemini-3.8-flash"]
    assert "gemini-3.5-flash-lite" in roster["tiers"]["tier_3_wide"]


def test_served_as_ignores_prefixes_and_version_suffixes():
    assert model_scout.served_as("gemini-3.8-flash", "gemini-3.8-flash") is None
    assert model_scout.served_as("gemini-3.8-flash", "models/gemini-3.8-flash-002") is None
    assert model_scout.served_as("gemini-3.8-flash", None) is None
    assert model_scout.served_as("gemini-2.5-flash", "gemini-3.8-flash") == "gemini-3.8-flash"
    assert model_scout.served_as("gemini-3.5-flash", "gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"


def test_googles_published_limits_win_and_no_free_tier_models_are_not_probed(listed, monkeypatch):
    official = {
        "per_day": {"gemini-4-hydrogen": 30, "gemini-4-carbon": None, "gemini-4-neon": 0, "gemini-3.8-flash": 20},
        "per_minute": {"gemini-4-hydrogen": 5},
    }
    monkeypatch.setattr(model_scout.quota_limits, "read_free_tier_limits", lambda: official)
    client = fake_client({m: "ok" for m in LISTED})

    roster = model_scout.run_scout(_peak(), client=client)

    assert "gemini-4-carbon" not in client.models.calls and "gemini-4-neon" not in client.models.calls
    assert roster["probes"]["gemini-4-carbon"] == "NO_FREE_TIER"
    assert roster["limits"]["gemini-4-hydrogen"] == 30
    assert roster["limit_sources"]["gemini-4-hydrogen"] == "google"
    assert roster["limit_sources"]["gemini-3.5-flash-lite"] == "config"  # not in Google's answer
    assert roster["per_minute_limits"] == {"gemini-4-hydrogen": 5}
    report = json.loads((config.LOGS_DIR / "model_scout.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert report["limits_from_google"] is True
