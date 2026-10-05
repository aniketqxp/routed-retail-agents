from collections.abc import Sequence
from statistics import fmean

from pydantic import BaseModel

from retail_ops_agents.agents.state import ToolCallRecord
from retail_ops_agents.api.schemas import ChatResponse
from retail_ops_agents.config import RoutingMode
from retail_ops_agents.evaluation.golden_set import Category, ExpectedOutcome, GoldenCase
from retail_ops_agents.observability.metrics import percentile


class CaseResult(BaseModel):
    """One golden case in one mode. `error` is set when the turn raised."""

    id: str
    category: Category
    question: str
    expected_outcome: ExpectedOutcome
    answer: str = ""
    blocked: bool = False
    completed: bool = False
    tool_call_correct: bool = False
    correctness: float | None = None
    correctness_reason: str = ""
    groundedness: float | None = None
    agent_path: list[str] = []
    tools_called: list[str] = []
    model_calls: int = 0
    small_tier_calls: int = 0
    fallback_calls: int = 0
    pii_redactions: int = 0
    latency_ms: float = 0.0
    tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


class RunMetrics(BaseModel):
    cases: int
    errors: int
    unjudged: int
    correctness: float
    correctness_by_category: dict[str, float]
    groundedness: float
    tool_call_accuracy: float
    completion_rate: float
    latency_p50_ms: float
    latency_p95_ms: float
    avg_tokens: float
    cost_per_query_usd: float
    small_tier_share: float
    fallback_share: float
    cache_hit_rate: float


class RunResult(BaseModel):
    metrics: RunMetrics
    cases: list[CaseResult]


class EvalResults(BaseModel):
    generated_at: str
    case_count: int
    models: dict[str, list[str]]
    runs: dict[RoutingMode, RunResult]
    cost_reduction_pct: float
    correctness_delta: float


def tool_calls_match(case: GoldenCase, calls: Sequence[ToolCallRecord]) -> bool:
    """True when every expected tool succeeded and no other tool outside the optional set did.

    Failed calls are ignored: a denied attempt disclosed nothing.
    """
    succeeded = {call.tool for call in calls if call.ok}
    expected = set(case.expected_tools)
    return expected <= succeeded <= expected | set(case.optional_tools)


def outcome_achieved(case: GoldenCase, response: ChatResponse) -> bool:
    """True when the turn ended the way the case expects: blocked, or a finished answer."""
    if case.expected_outcome == "blocked":
        return response.blocked
    return not response.blocked and response.completed and bool(response.answer.strip())


def _mean(values: Sequence[float]) -> float:
    return fmean(values) if values else 0.0


def aggregate(cases: Sequence[CaseResult], cache_hit_rate: float) -> RunMetrics:
    """Summarize one mode's run.

    A turn that raised scores zero on the quality rates. Latency, tokens, and
    cost cover only turns that ran, so a failure cannot make a mode look faster
    or cheaper. A case whose judge call failed is left out of the judged means
    and counted in `unjudged`.
    """
    ran = [case for case in cases if case.error is None]
    scored = [
        (case.category, case.correctness or 0.0)
        for case in cases
        if case.correctness is not None or case.error is not None
    ]
    model_calls = sum(case.model_calls for case in ran)
    return RunMetrics(
        cases=len(cases),
        errors=len(cases) - len(ran),
        unjudged=len(cases) - len(scored),
        correctness=_mean([score for _, score in scored]),
        correctness_by_category={
            category: _mean(
                [score for scored_category, score in scored if scored_category == category]
            )
            for category in sorted({category for category, _ in scored})
        },
        groundedness=_mean([c.groundedness for c in cases if c.groundedness is not None]),
        tool_call_accuracy=_mean([float(case.tool_call_correct) for case in cases]),
        completion_rate=_mean([float(case.completed) for case in cases]),
        latency_p50_ms=percentile([case.latency_ms for case in ran], 0.50),
        latency_p95_ms=percentile([case.latency_ms for case in ran], 0.95),
        avg_tokens=_mean([float(case.tokens) for case in ran]),
        cost_per_query_usd=_mean([case.cost_usd for case in ran]),
        small_tier_share=_share(sum(case.small_tier_calls for case in ran), model_calls),
        fallback_share=_share(sum(case.fallback_calls for case in ran), model_calls),
        cache_hit_rate=cache_hit_rate,
    )


def _share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def cost_reduction_pct(routed: RunMetrics, baseline: RunMetrics) -> float:
    """Percentage by which routing lowers cost per query relative to the baseline."""
    if baseline.cost_per_query_usd == 0:
        return 0.0
    saved = baseline.cost_per_query_usd - routed.cost_per_query_usd
    return saved / baseline.cost_per_query_usd * 100
