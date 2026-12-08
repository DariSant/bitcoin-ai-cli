"""Gemini call policy (AGENTS.md §5): retries, fallback, no-fallback errors and timeouts."""

import json

import httpx
import pytest
from google.genai import errors

from btc_cli import agents, config
from tests.conftest import FALLBACK_MODEL, PRIMARY_MODEL
from tests.helpers import files_under, stub_liquidation_feed


def server_error(code: int = 503) -> errors.ServerError:
    return errors.ServerError(code, {"error": {"code": code, "message": "The model is overloaded.", "status": "UNAVAILABLE"}})


def client_error(code: int, retry_delay: str | None = None) -> errors.ClientError:
    error = {"code": code, "message": "client error", "status": "RESOURCE_EXHAUSTED" if code == 429 else "INVALID"}
    if retry_delay:
        error["details"] = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}]
    return errors.ClientError(code, {"error": error})


def ask(gemini, router=None):
    return agents.query_llm_with_fallback(gemini, "prompt", None, "agent_test", "BTC/USDT", router)


def test_a_temporary_server_error_is_retried_on_the_same_model(gemini):
    gemini.script = [server_error(503), "answer"]

    assert ask(gemini) == ("answer", PRIMARY_MODEL)
    assert gemini.models_used() == [PRIMARY_MODEL, PRIMARY_MODEL]
    assert gemini.sleeps == [2.0]


def test_a_timeout_is_retried(gemini):
    gemini.script = [httpx.ReadTimeout("timed out"), "answer"]

    assert ask(gemini) == ("answer", PRIMARY_MODEL)
    assert gemini.sleeps == [2.0]


def test_three_server_errors_move_the_call_to_the_fallback(gemini):
    gemini.script = [server_error(), server_error(), server_error(), "answer"]

    assert ask(gemini) == ("answer", FALLBACK_MODEL)
    assert gemini.models_used() == [PRIMARY_MODEL] * 3 + [FALLBACK_MODEL]
    assert gemini.sleeps == [2.0, 4.0]


def test_a_429_waits_as_long_as_gemini_asks(gemini):
    gemini.script = [client_error(429, retry_delay="7s"), "answer"]

    assert ask(gemini) == ("answer", PRIMARY_MODEL)
    assert gemini.sleeps == [7.0]


def test_a_429_asking_for_a_long_wait_falls_back_at_once(gemini):
    """E.g. the daily quota is used up: waiting an hour would block the scheduled run."""
    gemini.script = [client_error(429, retry_delay="3600s"), "answer"]

    assert ask(gemini) == ("answer", FALLBACK_MODEL)
    assert gemini.sleeps == []


@pytest.mark.parametrize("code", [400, 401, 403])
def test_request_key_and_permission_errors_stop_without_fallback(code, gemini):
    gemini.script = [client_error(code)]

    with pytest.raises(errors.ClientError):
        ask(gemini)
    assert gemini.models_used() == [PRIMARY_MODEL]
    assert gemini.sleeps == []


def test_a_bad_key_stops_run_with_exit_1_and_writes_no_trade_data(run_cli, gemini, exchange, monkeypatch, tmp_path):
    stub_liquidation_feed(monkeypatch, exchange)
    gemini.script = [client_error(401)]

    out = run_cli("run")

    assert out.exit_code == 1
    assert "AI processing failed" in out.output
    assert gemini.models_used() == ["gemini-3.6-flash"]
    assert not [f for f in files_under(tmp_path) if f.startswith("output_")]


def test_a_missing_model_falls_back_without_retrying(gemini):
    gemini.script = [client_error(404), "answer"]

    assert ask(gemini) == ("answer", FALLBACK_MODEL)
    assert gemini.sleeps == []


def test_both_models_failing_returns_no_answer_and_logs_the_fallback_error(gemini, caplog):
    gemini.script = [RuntimeError("primary down"), RuntimeError("fallback down")]

    assert ask(gemini) == (None, None)
    assert f"fallback model {FALLBACK_MODEL} failed too" in caplog.text
    assert "fallback down" in caplog.text


def test_once_the_primary_failed_the_run_goes_straight_to_the_fallback(gemini):
    router = agents.ModelRouter()
    gemini.script = [RuntimeError("primary down"), "first", "second"]

    assert ask(gemini, router) == ("first", FALLBACK_MODEL)
    assert ask(gemini, router) == ("second", FALLBACK_MODEL)
    assert gemini.models_used() == [PRIMARY_MODEL, FALLBACK_MODEL, FALLBACK_MODEL]


def test_without_a_router_each_call_tries_the_primary_again(gemini):
    gemini.script = [RuntimeError("primary down"), "first", "second"]

    ask(gemini)
    ask(gemini)
    assert gemini.models_used() == [PRIMARY_MODEL, FALLBACK_MODEL, PRIMARY_MODEL]


def test_max_attempts_1_means_no_retries(gemini, monkeypatch):
    monkeypatch.setattr(config, "GEMINI_MAX_ATTEMPTS", 1)
    gemini.script = [server_error(), "answer"]

    assert ask(gemini) == ("answer", FALLBACK_MODEL)
    assert gemini.sleeps == []


def test_every_client_has_the_configured_timeout(run_cli, gemini):
    gemini.models.list = lambda: []

    run_cli("check-setup")

    (kwargs,) = gemini.client_kwargs
    assert kwargs["http_options"].timeout == config.GEMINI_TIMEOUT_SECONDS * 1000


# --- Reply validation (TODO.md "AI responses are not validated") ---

VALID_MANAGER = {"executive_summary": "s", "confluence_matrix": "c", "risk_vector": "r", "final_verdict": "GO LONG"}


def test_a_valid_reply_is_returned_exactly_as_parsed():
    text = json.dumps({**VALID_MANAGER, "extra": "kept"})
    assert agents.parse_reply(text, agents.Agent3ManagerSchema, "agent_3_defensive") == {**VALID_MANAGER, "extra": "kept"}


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        ("this is not json", "Invalid JSON"),
        (json.dumps({k: v for k, v in VALID_MANAGER.items() if k != "final_verdict"}), "final_verdict: Field required"),
        (json.dumps({**VALID_MANAGER, "final_verdict": "BUY"}), "final_verdict: Input should be 'GO LONG', 'GO SHORT' or 'SIT ON HANDS'"),
        (json.dumps({**VALID_MANAGER, "risk_vector": 5}), "risk_vector: Input should be a valid string"),
        (json.dumps(["not", "an", "object"]), "Input should be an object"),
    ],
    ids=["not-json", "missing-verdict", "unknown-verdict", "wrong-type", "not-an-object"],
)
def test_an_invalid_reply_names_the_problem(reply, reason):
    with pytest.raises(agents.InvalidReplyError) as raised:
        agents.parse_reply(reply, agents.Agent3ManagerSchema, "agent_3_defensive")
    assert reason in raised.value.reason
    assert raised.value.raw == reply


def test_a_bias_outside_the_schema_is_rejected_for_agent_1():
    reply = {"general_analysis": "a", "trend_state": "t", "momentum_divergence": "m", "key_level_interaction": "k", "bias": "VERY_BULLISH"}
    with pytest.raises(agents.InvalidReplyError, match="bias"):
        agents.parse_reply(json.dumps(reply), agents.Agent1TechSchema, "agent_1_technical")


# --- Skill loader & LiquidationSchema ---


def test_load_skill_prompt_strips_frontmatter_for_all_trading_skills():
    for name in ("technical-analyst", "volume-liquidity", "liquidation-heatmap-observer", "orchestrator-defensive", "orchestrator-greedy"):
        prompt = agents.load_skill_prompt(name)
        assert prompt
        assert not prompt.startswith("---")


def test_load_skill_prompt_raises_when_missing():
    with pytest.raises(FileNotFoundError):
        agents.load_skill_prompt("nonexistent-skill")


def test_skill_volume_prompt_uses_real_data_keys():
    prompt = agents.build_skill_volume_prompt('{"4H_Timeframe": {"va_status": "INSIDE_VALUE", "dist_poc_percent": 0.5}}')
    assert "va_status" in prompt
    assert "dist_poc_percent" in prompt
    assert "price_to_va_status" not in prompt
    assert "distance_to_poc_percent" not in prompt


def test_skill_orchestrator_prompt_includes_all_three_subagent_reports():
    tech = {"bias": "BULLISH"}
    vol = {"bias": "BULLISH"}
    liq = {"bias": "BULLISH", "nearest_15m_nodes": "ABOVE: 55000"}
    for strategy in ("defensive", "greedy"):
        prompt = agents.build_skill_orchestrator_prompt(strategy, tech, vol, liq, 53000.0)
        assert "Technical Analyst Report:" in prompt
        assert "Volume & Liquidity Report:" in prompt
        assert "Liquidation Heatmap Observer Report:" in prompt
        assert "Price: $53000.0" in prompt


def test_liquidation_schema_validation():
    valid = {
        "general_analysis": "Dense short pool above.",
        "nearest_15m_nodes": "ABOVE: $55,349 (+4.2%) | BELOW: $52,655 (-0.9%) | IMBALANCE: UPSIDE_POOL",
        "nearest_4h_nodes": "ABOVE: $55,239 (+4.0%) | BELOW: $50,633 (-4.7%) | IMBALANCE: UPSIDE_POOL",
        "crowding_and_squeeze": "CROWDING: CROWDED_SHORTS | FUNDING: +0.0036% | RISK: SQUEEZE_RISK",
        "bias": "BULLISH",
    }
    assert agents.parse_reply(json.dumps(valid), agents.LiquidationSchema, "liquidation_observer") == valid

    invalid = {**valid, "bias": "WRONG"}
    with pytest.raises(agents.InvalidReplyError, match="bias"):
        agents.parse_reply(json.dumps(invalid), agents.LiquidationSchema, "liquidation_observer")


def test_vol_payload_and_orchestrator_prompt_include_candidate_targets_when_given():
    d4h = {"price": 70000.0, "volume": 100.0, "vma_20": 90.0, "poc_price": 71000.0, "vah": 72000.0, "val": 69000.0, "va_status": "INSIDE_VALUE", "dist_poc_percent": -1.4}
    d15 = {"price": 70000.0, "volume": 10.0, "vma_20": 9.0, "poc_price": 70100.0, "vah": 70500.0, "val": 69500.0, "va_status": "INSIDE_VALUE", "dist_poc_percent": -0.14}
    targets = {
        "long": [{"label": "4h_poc", "price": 71000.0, "within_reach": True, "clears_min_rr": True, "estimated_net_rr": 1.9}],
        "short": [{"label": "4h_val", "price": 69000.0, "within_reach": True, "clears_min_rr": True, "estimated_net_rr": 1.9}],
    }
    vol_json = json.loads(agents.build_vol_payload(d4h, d15, candidate_targets=targets))
    assert vol_json["Candidate_Targets"]["long"][0]["label"] == "4h_poc"

    orch_prompt = agents.build_skill_orchestrator_prompt(
        "defensive", {"bias": "BULLISH"}, {"bias": "BULLISH"}, {"bias": "BULLISH"}, 70000.0, candidate_targets=targets,
    )
    assert "OPERATOR-VALIDATED TARGET CANDIDATES" in orch_prompt
    assert "4h_poc" in orch_prompt


def _usage_lines() -> list[dict]:
    path = config.LOGS_DIR / "token_usage.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_successful_call_logs_its_token_usage(gemini, monkeypatch):
    from types import SimpleNamespace

    usage = SimpleNamespace(prompt_token_count=1800, candidates_token_count=400, thoughts_token_count=900, total_token_count=3100)
    monkeypatch.setattr(gemini, "_generate_content", lambda model, contents, config=None: SimpleNamespace(text="answer", usage_metadata=usage))
    monkeypatch.setattr(gemini.models, "generate_content", gemini._generate_content)

    assert ask(gemini) == ("answer", PRIMARY_MODEL)

    [line] = _usage_lines()
    assert line["role"] == "agent_test"
    assert line["model"] == PRIMARY_MODEL
    assert (line["prompt_tokens"], line["output_tokens"], line["thinking_tokens"], line["total_tokens"]) == (1800, 400, 900, 3100)


def test_a_reply_without_usage_data_still_logs_and_never_fails_the_call(gemini):
    gemini.script = ["answer"]  # the fake reply has no usage_metadata

    assert ask(gemini) == ("answer", PRIMARY_MODEL)
    [line] = _usage_lines()
    assert line["total_tokens"] is None


def test_a_broken_token_log_never_fails_the_call(gemini, monkeypatch):
    def broken(record):
        raise OSError("disk full")

    monkeypatch.setattr(agents.storage, "append_token_usage", broken)
    gemini.script = ["answer"]

    assert ask(gemini) == ("answer", PRIMARY_MODEL)


def test_after_the_last_retry_the_real_server_error_is_raised(gemini, monkeypatch):
    # Regression 2026-12-04: a bare `raise` outside the except block raised
    # "RuntimeError: No active exception to reraise" instead of the 504.
    gemini.script = [server_error(504), server_error(504), server_error(504)]
    with pytest.raises(errors.ServerError) as caught:
        agents._generate(gemini, PRIMARY_MODEL, "prompt", None, "agent_test")
    assert caught.value.code == 504


def _core_peak():
    from datetime import datetime, timezone
    return datetime(2026, 12, 3, 14, 0, tzinfo=timezone.utc)  # 15:00 Paris


def test_a_busy_model_is_skipped_for_this_call_but_not_ruled_out_for_the_day(gemini, tmp_path):
    from btc_cli.quota_router import QuotaCoordinator

    coord = QuotaCoordinator(tmp_path / "quota_state.json")
    now = _core_peak()
    first = coord.select_model("orchestrator_greedy", now)
    gemini.script = [server_error(504), server_error(504), server_error(504), "answer"]

    text, used = agents.query_llm_with_quota(gemini, "prompt", None, "orchestrator_greedy", coord, now_utc=now)

    assert text == "answer" and used != first
    assert coord.remaining(first, now) > 0  # still usable on the next cycle
    assert coord.daily_plan_summary(now)["alerts"] == []


def test_a_retired_model_404_is_ruled_out_for_the_day(gemini, tmp_path):
    from btc_cli.quota_router import QuotaCoordinator

    coord = QuotaCoordinator(tmp_path / "quota_state.json")
    now = _core_peak()
    first = coord.select_model("orchestrator_greedy", now)
    gemini.script = [client_error(404), "answer"]

    text, used = agents.query_llm_with_quota(gemini, "prompt", None, "orchestrator_greedy", coord, now_utc=now)

    assert text == "answer" and used != first
    assert coord.remaining(first, now) == 0


def _quota_429(quota_id: str, value: str, retry_delay: str) -> errors.ClientError:
    return errors.ClientError(429, {"error": {
        "code": 429, "message": "quota exceeded", "status": "RESOURCE_EXHAUSTED",
        "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [{"quotaId": quota_id, "quotaValue": value}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay},
        ],
    }})


def test_a_per_minute_429_skips_the_model_for_this_call_only(gemini, tmp_path):
    # Free-tier Flash models allow 5 requests a minute: hitting that is not a used-up day.
    from btc_cli.quota_router import QuotaCoordinator

    coord = QuotaCoordinator(tmp_path / "quota_state.json")
    now = _core_peak()
    first = coord.select_model("orchestrator_greedy", now)
    gemini.script = [_quota_429("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", "5", "120s"), "answer"]

    text, used = agents.query_llm_with_quota(gemini, "prompt", None, "orchestrator_greedy", coord, now_utc=now)

    assert text == "answer" and used != first
    assert coord.remaining(first, now) > 0
    assert coord.daily_plan_summary(now)["alerts"] == []


def test_a_per_day_429_still_rules_the_model_out_for_the_day(gemini, tmp_path):
    from btc_cli.quota_router import QuotaCoordinator

    coord = QuotaCoordinator(tmp_path / "quota_state.json")
    now = _core_peak()
    first = coord.select_model("orchestrator_greedy", now)
    gemini.script = [_quota_429("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "20", "3600s"), "answer"]

    agents.query_llm_with_quota(gemini, "prompt", None, "orchestrator_greedy", coord, now_utc=now)

    assert coord.remaining(first, now) == 0
