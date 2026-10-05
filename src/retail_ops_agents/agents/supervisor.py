import json
import logging

from langchain_core.messages import AnyMessage, HumanMessage
from pydantic import BaseModel, Field, ValidationError, model_validator

from retail_ops_agents.agents.specialist import STYLE_INSTRUCTIONS, AgentDeps
from retail_ops_agents.agents.state import PlanStep, StepResult, TurnContext
from retail_ops_agents.routing.model_router import (
    Message,
    ModelCallError,
    ModelCallRecord,
)

logger = logging.getLogger(__name__)

MAX_PLAN_STEPS = 4

PLANNER_PROMPT = """You are the supervisor of a retail operations assistant.
Split the user's latest message into an ordered plan for these specialists:
- policy_agent: company policies (returns, pricing, replenishment, safety stock rules,
  supplier terms, data handling, store operations).
- data_agent: sales, revenue, units, inventory levels, and store facts from the database.
- supply_agent: suppliers, which supplier provides which product, and which products
  and stores a supplier or region disruption affects.

Rules:
- Use one step when one specialist can answer. Use several steps, in the order they
  should run, when the question spans specialists. Later steps see earlier results.
- Each task must be a self-contained instruction: resolve references to earlier
  messages and keep every identifier, date, and number the user gave.
- If the message is outside these three domains, return no steps and a one-sentence
  reply saying what this assistant covers.

Return only a JSON object:
{"steps": [{"agent": "policy_agent|data_agent|supply_agent", "task": "..."}], "reply": ""}"""

SYNTHESIS_PROMPT = """You are the supervisor of a retail operations assistant.
Combine the specialist findings into one answer to the user's question.
- Use only facts present in the findings. Keep their numbers, identifiers, and
  bracketed source citations unchanged.
- If a finding reports that something could not be retrieved, say so."""


class Plan(BaseModel):
    steps: list[PlanStep] = Field(default_factory=list, max_length=MAX_PLAN_STEPS)
    reply: str = ""

    @model_validator(mode="after")
    def _steps_or_reply(self) -> "Plan":
        if not self.steps and not self.reply.strip():
            raise ValueError("a plan needs at least one step or a reply")
        return self


class PlanOutcome(BaseModel):
    plan: Plan
    model_calls: list[ModelCallRecord]


def _parse_plan(content: str) -> Plan:
    # Some providers wrap JSON in a code fence even in JSON mode.
    body = content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    return Plan.model_validate(json.loads(body))


def _chat_history(messages: list[AnyMessage], window: int) -> list[Message]:
    return [
        {
            "role": "user" if isinstance(message, HumanMessage) else "assistant",
            "content": message.text,
        }
        for message in messages[-window:]
    ]


async def plan_turn(deps: AgentDeps, messages: list[AnyMessage], turn: TurnContext) -> PlanOutcome:
    """Ask the model for a step plan; one repair attempt, then ModelCallError."""
    question = messages[-1].text
    decision = await deps.classifier.assign_tier(question, step="supervisor", mode=turn.mode)
    records = [decision.record] if decision.record else []
    request: list[Message] = [
        {"role": "system", "content": PLANNER_PROMPT},
        *_chat_history(messages, deps.history_window),
    ]
    for attempt in ("first", "repair"):
        with deps.tracer.observation("supervisor.plan", "generation", question) as observation:
            reply = await deps.router.complete(
                request, tier=decision.tier, step="supervisor", json_mode=True
            )
            observation.record(output=reply.content, usage=reply.record)
        records.append(reply.record)
        try:
            return PlanOutcome(plan=_parse_plan(reply.content), model_calls=records)
        except (json.JSONDecodeError, ValidationError) as error:
            logger.warning("supervisor plan rejected on %s attempt: %s", attempt, error)
            request = [
                *request,
                {"role": "assistant", "content": reply.content},
                {
                    "role": "user",
                    "content": f"That was not a valid plan ({error}). Return only the JSON object.",
                },
            ]
    raise ModelCallError("supervisor did not return a valid plan after one repair attempt")


async def synthesize(
    deps: AgentDeps, question: str, results: list[StepResult], turn: TurnContext
) -> tuple[str, ModelCallRecord]:
    """Merge several step results into one answer on the large tier."""
    findings = "\n\n".join(
        f"{result.agent} (task: {result.task}):\n{result.answer}" for result in results
    )
    request: list[Message] = [
        {
            "role": "system",
            "content": f"{SYNTHESIS_PROMPT}\n{STYLE_INSTRUCTIONS[turn.response_style]}",
        },
        {"role": "user", "content": f"Question: {question}\n\nFindings:\n{findings}"},
    ]
    with deps.tracer.observation("supervisor.synthesize", "generation", question) as observation:
        # Merging findings without dropping or altering figures is the step where
        # a weak model costs accuracy, so both routing modes use the large tier.
        reply = await deps.router.complete(request, tier="large", step="synthesize")
        observation.record(output=reply.content, usage=reply.record)
    return reply.content, reply.record
