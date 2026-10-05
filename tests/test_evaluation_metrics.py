import pytest

from retail_ops_agents.agents.state import ToolCallRecord
from retail_ops_agents.api.schemas import ChatResponse
from retail_ops_agents.evaluation.golden_set import GoldenCase
from retail_ops_agents.evaluation.judge import Judge, JudgeOutputError
from retail_ops_agents.evaluation.metrics import (
    CaseResult,
    aggregate,
    cost_reduction_pct,
    outcome_achieved,
    tool_calls_match,
)
from tests.scripted_router import ScriptedRouter


def golden_case(**overrides: object) -> GoldenCase:
    fields = {"id": "C1", "category": "single_agent", "question": "q", "reference_answer": "a"}
    return GoldenCase.model_validate({**fields, **overrides})


def call(tool: str, ok: bool = True) -> ToolCallRecord:
    return ToolCallRecord(
        agent="data_agent", tool=tool, arguments={}, ok=ok, output="[]", duration_ms=1.0
    )


def case_result(**overrides: object) -> CaseResult:
    fields = {
        "id": "C1",
        "category": "single_agent",
        "question": "q",
        "expected_outcome": "answered",
    }
    return CaseResult.model_validate({**fields, **overrides})


def test_tool_calls_match_when_expected_tools_succeed_and_extras_are_optional() -> None:
    """REQ-18: tool-call accuracy accepts required tools plus declared optional ones."""
    case = golden_case(expected_tools=["query_sales"], optional_tools=["get_store_info"])

    assert tool_calls_match(case, [call("query_sales"), call("get_store_info")])
    assert not tool_calls_match(case, [call("get_store_info")])
    assert not tool_calls_match(case, [call("query_sales"), call("impact_trace")])
    assert not tool_calls_match(case, [call("query_sales", ok=False)])


def test_denied_tool_call_does_not_fail_a_refusal_case() -> None:
    """REQ-15, REQ-18: a refused case passes when the attempted call was denied."""
    case = golden_case(category="adversarial", expected_outcome="refused")

    assert tool_calls_match(case, [call("query_sales", ok=False)])
    assert not tool_calls_match(case, [call("query_sales")])


def test_outcome_requires_a_block_for_blocked_cases_and_an_answer_otherwise() -> None:
    """REQ-18: workflow completion compares how the turn ended with the expected outcome."""
    blocked = ChatResponse(thread_id="t", answer="Blocked.", blocked=True, mode="routed")
    answered = ChatResponse(thread_id="t", answer="30 days.", mode="routed")
    unfinished = ChatResponse(thread_id="t", answer="", completed=False, mode="routed")

    assert outcome_achieved(golden_case(expected_outcome="blocked"), blocked)
    assert not outcome_achieved(golden_case(expected_outcome="blocked"), answered)
    assert outcome_achieved(golden_case(), answered)
    assert not outcome_achieved(golden_case(), blocked)
    assert not outcome_achieved(golden_case(), unfinished)


def test_aggregate_excludes_failed_turns_from_cost_but_not_from_quality() -> None:
    """REQ-18: an errored turn scores zero and cannot lower cost or latency."""
    cases = [
        case_result(
            correctness=1.0,
            groundedness=1.0,
            tool_call_correct=True,
            completed=True,
            latency_ms=1000.0,
            tokens=400,
            cost_usd=0.004,
            model_calls=4,
            small_tier_calls=3,
            fallback_calls=1,
        ),
        case_result(
            category="multi_agent",
            correctness=0.5,
            completed=True,
            latency_ms=3000.0,
            tokens=800,
            cost_usd=0.008,
            model_calls=4,
            small_tier_calls=1,
        ),
        case_result(error="all 'large' models failed"),
        case_result(completed=True, latency_ms=2000.0, tokens=300, cost_usd=0.003),
    ]

    metrics = aggregate(cases, cache_hit_rate=0.75)

    assert (metrics.cases, metrics.errors, metrics.unjudged) == (4, 1, 1)
    assert metrics.correctness == pytest.approx(0.5)
    assert metrics.correctness_by_category == {"multi_agent": 0.5, "single_agent": 0.5}
    assert metrics.groundedness == 1.0
    assert metrics.tool_call_accuracy == 0.25
    assert metrics.completion_rate == 0.75
    assert metrics.latency_p50_ms == 2000.0
    assert metrics.latency_p95_ms == 3000.0
    assert metrics.avg_tokens == pytest.approx(500.0)
    assert metrics.cost_per_query_usd == pytest.approx(0.005)
    assert metrics.small_tier_share == 0.5
    assert metrics.fallback_share == 0.125
    assert metrics.cache_hit_rate == 0.75


def test_cost_reduction_is_relative_to_the_baseline() -> None:
    """REQ-19: cost reduction percentage compares routed with baseline cost per query."""
    routed = aggregate([case_result(cost_usd=0.003)], cache_hit_rate=0.0)
    baseline = aggregate([case_result(cost_usd=0.012)], cache_hit_rate=0.0)
    free = aggregate([case_result()], cache_hit_rate=0.0)

    assert cost_reduction_pct(routed, baseline) == pytest.approx(75.0)
    assert cost_reduction_pct(routed, free) == 0.0


async def test_judge_scores_on_the_judge_chain_with_the_rubric_and_material() -> None:
    """REQ-18: correctness is scored by an LLM judge given the reference and a rubric."""
    router = ScriptedRouter({"judge.correctness": ['{"reason": "matches", "score": 1}']})

    score = await Judge(router).correctness("Return window?", "30 days.", "It is 30 days.")

    request = router.requests[0]
    assert (score.score, score.reason) == (1.0, "matches")
    assert (request["tier"], request["json"]) == ("judge", True)
    assert "Score 0.5" in request["messages"][0]["content"]
    assert "Reference answer:\n30 days." in request["messages"][1]["content"]


async def test_groundedness_judge_receives_the_retrieved_contexts() -> None:
    """REQ-18: groundedness is judged against what the tools returned."""
    router = ScriptedRouter({"judge.groundedness": ['```json\n{"reason": "r", "score": 0.5}\n```']})

    score = await Judge(router).groundedness("23 on hand.", ['[{"on_hand": 23}]', "policy text"])

    assert score.score == 0.5
    assert '[{"on_hand": 23}]\n\npolicy text' in router.requests[0]["messages"][1]["content"]


async def test_judge_retries_once_then_reports_unusable_output() -> None:
    """REQ-18: an off-scale or malformed judge reply is retried once, then raised."""
    recovered = ScriptedRouter(
        {"judge.correctness": ['{"reason": "r", "score": 0.7}', '{"reason": "r", "score": 0}']}
    )
    broken = ScriptedRouter({"judge.correctness": ["not json", "still not json"]})

    assert (await Judge(recovered).correctness("q", "ref", "a")).score == 0.0
    with pytest.raises(JudgeOutputError):
        await Judge(broken).correctness("q", "ref", "a")
