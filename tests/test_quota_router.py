"""Unit tests for the 4-tier Daily Organizational Chart Quota & Model Coordinator."""

from datetime import datetime, timezone

from btc_cli import config
from btc_cli.quota_router import (
    ORCHESTRATOR_ROLES,
    SUBAGENT_ROLES,
    QuotaCoordinator,
    build_daily_chart,
    is_peak_hours,
    quota_day_key,
    window_for_hour,
)


def _utc(year: int, month: int, day: int, hour: int, minute: int = 0) -> datetime:
    return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)


def test_window_classification_for_paris_core_outer_and_offpeak():
    assert window_for_hour(11) == "off_peak"
    assert window_for_hour(12) == "outer_peak"
    assert window_for_hour(14) == "core_peak"
    assert window_for_hour(18) == "core_peak"
    assert window_for_hour(19) == "outer_peak"
    assert window_for_hour(22) == "off_peak"

    # Winter CET = UTC+1: 12:00 Paris = 11:00 UTC; 22:00 Paris = 21:00 UTC
    assert not is_peak_hours(_utc(2026, 12, 3, 10, 59))
    assert is_peak_hours(_utc(2026, 12, 3, 11, 0))
    assert not is_peak_hours(_utc(2026, 12, 3, 21, 0))


def test_daily_chart_allocates_tier0_tier1_orchestrator_and_tier2_subagents_at_reset(tmp_path):
    coord = QuotaCoordinator(tmp_path / "quota_state.json")

    # Core peak: 14:00-18:30 Paris -> winter 13:00-17:30 UTC
    core_time = _utc(2026, 12, 3, 14, 0)  # 15:00 Paris
    assert coord.select_model("orchestrator_defensive", core_time) == "gemini-4-hydrogen"
    assert coord.select_model("orchestrator_greedy", core_time) == "gemini-4-hydrogen"
    assert coord.select_model("subagent_technical", core_time) in config.GEMINI_TIERS["tier_2"]
    assert coord.select_model("subagent_volume", core_time) in config.GEMINI_TIERS["tier_2"]
    assert coord.select_model("subagent_liquidation", core_time) in config.GEMINI_TIERS["tier_2"]

    # Outer peak: 12:00-13:30 and 19:00-21:30 Paris -> winter 11:00 and 18:00 UTC
    outer_time = _utc(2026, 12, 3, 11, 30)  # 12:30 Paris
    assert coord.select_model("orchestrator_defensive", outer_time) == "gemini-3.8-flash"
    assert coord.select_model("orchestrator_greedy", outer_time) == "gemini-3.8-flash"
    # tier_2 (20 RPD) is spent at core peak, so outer-peak subagents run on tier_3_wide
    assert coord.select_model("subagent_technical", outer_time) in config.GEMINI_TIERS["tier_3_wide"]

    # Off-peak: 09:30 Paris (shortly after 00:00 PT reset) -> tier_3_wide
    offpeak_time = _utc(2026, 12, 3, 8, 30)
    assert coord.select_model("orchestrator_defensive", offpeak_time) == "gemini-3.5-flash-lite"
    assert coord.select_model("subagent_liquidation", offpeak_time) == "gemini-3.5-flash-lite"

    breakdown = coord.window_breakdown(core_time)
    assert breakdown["core_peak"]["orchestrator"] == ["gemini-4-hydrogen"]
    assert breakdown["outer_peak"]["orchestrator"] == ["gemini-3.8-flash"]
    # tier_2 has 20 RPD for 60 peak subagent calls: the rest fall to tier_3_wide
    assert breakdown["core_peak"]["subagents"] == ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    assert breakdown["outer_peak"]["subagents"] == ["gemini-3.5-flash-lite"]
    assert breakdown["off_peak"]["orchestrator"] == ["gemini-3.5-flash-lite"]
    assert breakdown["off_peak"]["subagents"] == ["gemini-3.5-flash-lite"]


def test_surplus_upper_tier_quota_automatically_flows_to_subagents_and_offpeak(monkeypatch):
    limits = dict(config.GEMINI_MODEL_LIMITS)
    limits["gemini-4-hydrogen"] = 40  # extra 20 RPD beyond core_peak Orchestrator
    limits["gemini-3.6-flash"] = 80   # extra 60 RPD in tier_2
    chart = build_daily_chart(model_limits=limits)

    # Core peak Orchestrator gets tier_0; outer_peak Orchestrator also gets tier_0 surplus!
    assert chart["14:00"]["orchestrator_defensive"] == "gemini-4-hydrogen"
    assert chart["12:00"]["orchestrator_defensive"] == "gemini-4-hydrogen"
    # Outer peak Orchestrator surplus of tier_1 flows to peak Subagents
    assert chart["14:00"]["subagent_technical"] == "gemini-3.8-flash"
    # Off-peak still defaults to tier_3_wide unless forced
    assert chart["03:00"]["orchestrator_defensive"] == "gemini-3.5-flash-lite"


def test_midday_exhaustion_cascades_cleanly_to_lower_tier_and_records_alert(tmp_path):
    coord = QuotaCoordinator(tmp_path / "quota_state.json")
    core_time = _utc(2026, 12, 3, 14, 0)  # 15:00 Paris

    coord.mark_exhausted("gemini-4-hydrogen", core_time, observed_limit=15, reason="429_daily_quota")
    assert coord.remaining("gemini-4-hydrogen", core_time) == 0

    # Core-peak Orchestrator drops smoothly to tier_1 (gemini-3.8-flash)
    assert coord.select_model("orchestrator_defensive", core_time) == "gemini-3.8-flash"

    # Exhausting tier_1 & tier_2 still lands safely on tier_3_wide
    for m in ("gemini-3.8-flash", "gemini-3.6-flash"):
        coord.mark_exhausted(m, core_time)
    assert coord.select_model("orchestrator_defensive", core_time) == "gemini-3.5-flash-lite"
    assert coord.select_model("subagent_technical", core_time) == "gemini-3.5-flash-lite"

    summary = coord.daily_plan_summary(core_time)
    assert len(summary["alerts"]) == 3
    assert summary["alerts"][0]["model"] == "gemini-4-hydrogen"
    assert summary["alerts"][0]["tier"] == "tier_0"


def test_pacific_midnight_reset_rebuilds_chart_and_clears_alerts(tmp_path):
    state_file = tmp_path / "quota_state.json"
    coord = QuotaCoordinator(state_file)
    # 2026-12-03 23:30 PT = 2026-12-04 07:30 UTC
    before_reset = _utc(2026, 12, 4, 7, 30)
    assert quota_day_key(before_reset) == "2026-12-03"
    coord.mark_exhausted("gemini-4-hydrogen", before_reset, observed_limit=15)

    # 2026-12-04 00:05 PT = 2026-12-04 08:05 UTC -> new day
    after_reset = _utc(2026, 12, 4, 8, 5)
    assert quota_day_key(after_reset) == "2026-12-04"
    reloaded = QuotaCoordinator(state_file)
    assert reloaded.remaining("gemini-4-hydrogen", after_reset) == 20
    assert reloaded.daily_plan_summary(after_reset)["alerts"] == []
    assert reloaded.select_model("orchestrator_defensive", _utc(2026, 12, 4, 14, 0)) == "gemini-4-hydrogen"


def test_corrupted_quota_state_is_preserved_without_overwriting(tmp_path):
    state_file = tmp_path / "quota_state.json"
    state_file.write_bytes(b"{broken-json")

    coord = QuotaCoordinator(state_file)
    core_time = _utc(2026, 12, 3, 14, 0)
    assert coord.select_model("orchestrator_defensive", core_time) == "gemini-4-hydrogen"
    coord.record_call("gemini-4-hydrogen", core_time)

    assert state_file.read_bytes() == b"{broken-json"
    summary = coord.daily_plan_summary(core_time)
    assert summary["window"] == "core_peak"
    assert summary["models"]["gemini-4-hydrogen"]["used"] == 1
    assert set(summary["slot_assignments"]) == set(ORCHESTRATOR_ROLES + SUBAGENT_ROLES)
