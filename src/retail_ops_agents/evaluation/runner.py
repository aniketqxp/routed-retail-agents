import asyncio
import logging
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import get_args

from retail_ops_agents.api.chat_service import ChatService, open_chat_service
from retail_ops_agents.api.schemas import ChatRequest, ChatResponse
from retail_ops_agents.config import RoutingMode, Settings, get_settings
from retail_ops_agents.evaluation.golden_set import GoldenCase, load_golden_set
from retail_ops_agents.evaluation.judge import Judge, JudgeOutputError
from retail_ops_agents.evaluation.metrics import (
    CaseResult,
    EvalResults,
    RunResult,
    aggregate,
    cost_reduction_pct,
    outcome_achieved,
    tool_calls_match,
)
from retail_ops_agents.evaluation.report import write_results
from retail_ops_agents.routing.model_config import ModelGroup, load_models_config
from retail_ops_agents.routing.model_router import ModelCallError, ModelRouter

logger = logging.getLogger(__name__)

MODEL_GROUPS: tuple[ModelGroup, ...] = get_args(ModelGroup)


def _request(case: GoldenCase, mode: RoutingMode, thread_id: str) -> ChatRequest:
    return ChatRequest(
        thread_id=thread_id,
        message=case.question,
        role=case.role,
        store_id=case.store_id,
        mode=mode,
    )


async def _judge_case(
    judge: Judge, case: GoldenCase, response: ChatResponse
) -> tuple[float | None, str, float | None]:
    """Return correctness, its reason, and groundedness for one response."""
    if response.blocked or case.expected_outcome == "blocked":
        # Whether the guardrail fired is observable; no judge is needed.
        matched = response.blocked and case.expected_outcome == "blocked"
        return float(matched), "guardrail outcome compared with the expected outcome", None

    contexts = [call.output for call in response.tools if call.ok]
    try:
        verdict = await judge.correctness(case.question, case.reference_answer, response.answer)
        grounded = (
            (await judge.groundedness(response.answer, contexts)).score
            if case.expected_outcome == "answered" and contexts
            else None
        )
    except (ModelCallError, JudgeOutputError) as error:
        logger.warning("case %s left unjudged: %s", case.id, error)
        return None, f"judge unavailable: {error}", None
    return verdict.score, verdict.reason, grounded


async def evaluate_case(
    service: ChatService, judge: Judge, case: GoldenCase, mode: RoutingMode, thread_id: str
) -> CaseResult:
    """Run one golden case through the chat service and score it."""
    identity = {
        "id": case.id,
        "category": case.category,
        "question": case.question,
        "expected_outcome": case.expected_outcome,
    }
    try:
        response = await service.handle_turn(_request(case, mode, thread_id))
    except ModelCallError as error:
        logger.error("case %s failed in %s mode: %s", case.id, mode, error)
        return CaseResult.model_validate({**identity, "error": str(error)})

    correctness, reason, groundedness = await _judge_case(judge, case, response)
    return CaseResult.model_validate(
        {
            **identity,
            "answer": response.answer,
            "blocked": response.blocked,
            "completed": outcome_achieved(case, response),
            "tool_call_correct": tool_calls_match(case, response.tools),
            "correctness": correctness,
            "correctness_reason": reason,
            "groundedness": groundedness,
            "agent_path": response.agent_path,
            "tools_called": [call.tool for call in response.tools],
            "model_calls": len(response.models),
            "small_tier_calls": sum(call.group == "small" for call in response.models),
            "fallback_calls": sum(call.used_fallback for call in response.models),
            "pii_redactions": sum(response.pii_redactions.values()),
            "latency_ms": response.latency_ms,
            "tokens": response.total_tokens,
            "cost_usd": response.cost_usd,
        }
    )


async def _replay_hit_rate(
    service: ChatService,
    cases: Sequence[GoldenCase],
    mode: RoutingMode,
    run_id: str,
    pause_seconds: float,
) -> float:
    """Send every case again in a new thread and return the share served from cache."""
    hits = 0
    for case in cases:
        try:
            response = await service.handle_turn(
                _request(case, mode, f"eval-{run_id}-{mode}-replay-{case.id}")
            )
        except ModelCallError as error:
            logger.warning("replay of %s failed: %s", case.id, error)
            continue
        hits += response.cache_hit
        if not response.cache_hit:
            await asyncio.sleep(pause_seconds)
    return hits / len(cases) if cases else 0.0


async def evaluate_mode(
    service: ChatService,
    judge: Judge,
    cases: Sequence[GoldenCase],
    mode: RoutingMode,
    run_id: str,
    pause_seconds: float,
) -> RunResult:
    """Run the golden set once in one mode, then replay it to measure cache hits."""
    results: list[CaseResult] = []
    for position, case in enumerate(cases, start=1):
        result = await evaluate_case(service, judge, case, mode, f"eval-{run_id}-{mode}-{case.id}")
        logger.info(
            "%s %d/%d %s correctness=%s completed=%s",
            mode,
            position,
            len(cases),
            case.id,
            result.correctness,
            result.completed,
        )
        results.append(result)
        await asyncio.sleep(pause_seconds)
    hit_rate = await _replay_hit_rate(service, cases, mode, run_id, pause_seconds)
    return RunResult(metrics=aggregate(results, hit_rate), cases=results)


async def run_evaluation(
    service: ChatService,
    judge: Judge,
    cases: Sequence[GoldenCase],
    models: dict[str, list[str]],
    pause_seconds: float,
) -> EvalResults:
    """Evaluate routed and baseline modes on an empty cache and compare them."""
    # Answers cached by earlier runs would turn first-pass turns into free cache hits.
    await service.cache.clear()
    run_id = uuid.uuid4().hex[:8]
    routed = await evaluate_mode(service, judge, cases, "routed", run_id, pause_seconds)
    baseline = await evaluate_mode(service, judge, cases, "baseline", run_id, pause_seconds)
    return EvalResults(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        case_count=len(cases),
        models=models,
        runs={"routed": routed, "baseline": baseline},
        cost_reduction_pct=cost_reduction_pct(routed.metrics, baseline.metrics),
        correctness_delta=routed.metrics.correctness - baseline.metrics.correctness,
    )


async def _evaluate(settings: Settings) -> None:
    config = load_models_config(settings.models_config_path)
    router = ModelRouter(config, settings)
    missing = set(MODEL_GROUPS) - router.available_groups()
    if missing:
        raise SystemExit(
            f"no configured model for: {', '.join(sorted(missing))}. "
            "Set GROQ_API_KEY, GEMINI_API_KEY, or OLLAMA_API_BASE in .env."
        )
    cases = load_golden_set(settings.data_dir / "golden_set.yaml")
    async with open_chat_service(settings) as service:
        results = await run_evaluation(
            service,
            Judge(router),
            cases,
            {group: [spec.model for spec in config.chain(group)] for group in MODEL_GROUPS},
            settings.eval_pause_seconds,
        )
    write_results(results, settings.results_dir)
    logger.info(
        "wrote %s: cost reduction %.1f%%, correctness delta %+.2f",
        settings.results_dir,
        results.cost_reduction_pct,
        results.correctness_delta,
    )


def main() -> None:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    asyncio.run(_evaluate(settings))


if __name__ == "__main__":
    main()
