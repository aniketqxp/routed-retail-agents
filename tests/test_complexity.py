import pytest

from retail_ops_agents.routing.complexity import (
    HIGH_THRESHOLD,
    LOW_THRESHOLD,
    ComplexityClassifier,
    complexity_score,
)
from retail_ops_agents.routing.model_router import ModelCallError
from tests.scripted_router import ScriptedRouter

SIMPLE = "What is the return window for opened electronics?"
AMBIGUOUS = "Which stores are below safety stock for ELEC-1002?"
COMPLEX = (
    "Compare September revenue for S01 and S03 across electronics and apparel, explain why "
    "S03 is lower, and recommend which SKUs should get emergency replenishment if the "
    "Ontario supplier SUP-01 is delayed."
)


def test_fixture_questions_fall_in_their_intended_score_bands() -> None:
    """REQ-07: the heuristic separates short lookups from compound analysis."""
    assert complexity_score(SIMPLE) <= LOW_THRESHOLD
    assert LOW_THRESHOLD < complexity_score(AMBIGUOUS) < HIGH_THRESHOLD
    assert complexity_score(COMPLEX) >= HIGH_THRESHOLD


async def test_short_lookup_is_assigned_small_without_a_model_call() -> None:
    """REQ-07: a low score routes to the small tier from heuristics alone."""
    router = ScriptedRouter({})

    decision = await ComplexityClassifier(router).assign_tier(
        SIMPLE, step="policy_agent", mode="routed"
    )

    assert (decision.tier, decision.decided_by) == ("small", "heuristic")
    assert router.requests == []


async def test_compound_analysis_is_assigned_large_without_a_model_call() -> None:
    """REQ-07: a high score routes to the large tier from heuristics alone."""
    router = ScriptedRouter({})

    decision = await ComplexityClassifier(router).assign_tier(
        COMPLEX, step="supervisor", mode="routed"
    )

    assert (decision.tier, decision.decided_by) == ("large", "heuristic")
    assert router.requests == []


@pytest.mark.parametrize(("verdict", "tier"), [("simple", "small"), ("Complex.", "large")])
async def test_ambiguous_score_defers_to_the_small_model(verdict: str, tier: str) -> None:
    """REQ-07: the ambiguous band asks the small model and keeps its usage record."""
    router = ScriptedRouter({"data_agent.classify": [verdict]})

    decision = await ComplexityClassifier(router).assign_tier(
        AMBIGUOUS, step="data_agent", mode="routed"
    )

    assert (decision.tier, decision.decided_by) == (tier, "model")
    assert router.requests[0]["tier"] == "small"
    assert decision.record is not None


async def test_unparseable_model_verdict_is_assigned_large() -> None:
    """REQ-07: an unusable verdict takes the accuracy-safe tier."""
    router = ScriptedRouter({"data_agent.classify": ["I cannot tell"]})

    decision = await ComplexityClassifier(router).assign_tier(
        AMBIGUOUS, step="data_agent", mode="routed"
    )

    assert decision.tier == "large"


async def test_failed_model_check_is_assigned_large() -> None:
    """REQ-07: an unavailable small model does not fail the step."""
    router = ScriptedRouter({"data_agent.classify": [ModelCallError("rate limited")]})

    decision = await ComplexityClassifier(router).assign_tier(
        AMBIGUOUS, step="data_agent", mode="routed"
    )

    assert (decision.tier, decision.record) == ("large", None)


@pytest.mark.parametrize("text", [SIMPLE, AMBIGUOUS, COMPLEX])
async def test_baseline_mode_assigns_large_and_skips_the_classifier(text: str) -> None:
    """REQ-07: baseline sends every step to the large tier."""
    router = ScriptedRouter({})

    decision = await ComplexityClassifier(router).assign_tier(
        text, step="data_agent", mode="baseline"
    )

    assert (decision.tier, decision.decided_by) == ("large", "baseline")
    assert router.requests == []
