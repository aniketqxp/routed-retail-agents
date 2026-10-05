import logging
import re
from typing import Literal

from pydantic import BaseModel

from retail_ops_agents.config import RoutingMode
from retail_ops_agents.routing.model_config import Tier
from retail_ops_agents.routing.model_router import ModelCallError, ModelCallRecord, ModelRouter

logger = logging.getLogger(__name__)

# Scores at or below LOW go to the small model, at or above HIGH to the large
# model. Between them the heuristic is not decisive and the small model is asked.
LOW_THRESHOLD = 1
HIGH_THRESHOLD = 4

_WORD = re.compile(r"[A-Za-z0-9'-]+")
_ENTITY = re.compile(r"\b(?:S\d{2}|SUP-\d{2}|[A-Z]{3,4}-\d{4})\b")
_CLAUSE_JOIN = re.compile(r"\b(?:and|then|also|as well as|plus|but)\b|[;?]", re.IGNORECASE)
_REASONING = re.compile(
    r"\b(?:compare|compared|versus|vs|why|explain|trend|impact|affected|affect|recommend"
    r"|should|rank|ranking|difference|relative|per|ratio|share|percent|percentage|average"
    r"|trade-?off|if|which stores?|across|each)\b",
    re.IGNORECASE,
)

_CLASSIFIER_PROMPT = (
    "Classify the task for model selection. Answer 'simple' if one lookup or one "
    "retrieved fact answers it. Answer 'complex' if it needs several lookups, "
    "arithmetic over results, comparison, or multi-step reasoning. "
    "Reply with exactly one word: simple or complex."
)


class TierDecision(BaseModel):
    tier: Tier
    score: int
    decided_by: Literal["baseline", "heuristic", "model"]
    record: ModelCallRecord | None = None


def complexity_score(text: str) -> int:
    """Heuristic complexity of a step: length, joined clauses, reasoning cues, entity spread."""
    words = len(_WORD.findall(text))
    score = (words > 18) + (words > 40)
    score += min(len(_CLAUSE_JOIN.findall(text)), 2)
    score += min(len({match.lower() for match in _REASONING.findall(text)}), 3)
    score += len(set(_ENTITY.findall(text))) >= 3
    return score


class ComplexityClassifier:
    """Assigns a model tier to a step from heuristics, asking the small model when unsure."""

    def __init__(self, router: ModelRouter) -> None:
        self._router = router

    async def assign_tier(self, text: str, *, step: str, mode: RoutingMode) -> TierDecision:
        """Return the tier for this step; baseline mode always returns large."""
        score = complexity_score(text)
        if mode == "baseline":
            return TierDecision(tier="large", score=score, decided_by="baseline")
        if score <= LOW_THRESHOLD:
            return TierDecision(tier="small", score=score, decided_by="heuristic")
        if score >= HIGH_THRESHOLD:
            return TierDecision(tier="large", score=score, decided_by="heuristic")

        try:
            reply = await self._router.complete(
                [
                    {"role": "system", "content": _CLASSIFIER_PROMPT},
                    {"role": "user", "content": text},
                ],
                tier="small",
                step=f"{step}.classify",
            )
        except ModelCallError as error:
            # Misrouting to the large model costs money; misrouting to the
            # small one costs accuracy, so an unavailable classifier goes large.
            logger.warning("complexity check failed for step %s, using large: %s", step, error)
            return TierDecision(tier="large", score=score, decided_by="heuristic")
        verdict = reply.content.strip().lower()
        tier: Tier = "small" if verdict.startswith("simple") else "large"
        return TierDecision(tier=tier, score=score, decided_by="model", record=reply.record)
