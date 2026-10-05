import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from langfuse import Langfuse, propagate_attributes

from retail_ops_agents.config import Settings
from retail_ops_agents.routing.model_router import ModelCallRecord

logger = logging.getLogger(__name__)

ObservationKind = Literal["span", "agent", "tool", "generation", "guardrail"]


class Observation(Protocol):
    def record(
        self,
        *,
        output: Any = None,
        usage: ModelCallRecord | None = None,
        error: str | None = None,
    ) -> None:
        """Attach the result of the observed work."""


class Tracer(Protocol):
    def turn(
        self, *, thread_id: str, role: str, mode: str, message: str
    ) -> AbstractContextManager[Observation]:
        """Open the root observation of one chat turn."""

    def observation(
        self, name: str, kind: ObservationKind, payload: Any = None
    ) -> AbstractContextManager[Observation]:
        """Open an observation nested under the current one."""

    def close(self) -> None:
        """Flush buffered traces."""


class _JsonlObservation:
    def __init__(self, node: dict[str, Any]) -> None:
        self._node = node

    def record(
        self,
        *,
        output: Any = None,
        usage: ModelCallRecord | None = None,
        error: str | None = None,
    ) -> None:
        if output is not None:
            self._node["output"] = output
        if usage is not None:
            self._node["usage"] = usage.model_dump()
        if error is not None:
            self._node["error"] = error


_current_node: ContextVar[dict[str, Any] | None] = ContextVar("current_trace_node", default=None)


class JsonlTracer:
    """Appends one JSON line per turn, with observations nested as a tree."""

    def __init__(self, traces_dir: Path) -> None:
        traces_dir.mkdir(parents=True, exist_ok=True)
        self._path = traces_dir / "traces.jsonl"

    @contextmanager
    def _node(self, node: dict[str, Any]) -> Iterator[_JsonlObservation]:
        parent = _current_node.get()
        if parent is not None:
            parent["observations"].append(node)
        token = _current_node.set(node)
        started = time.perf_counter()
        try:
            yield _JsonlObservation(node)
        except Exception as error:
            node.setdefault("error", f"{type(error).__name__}: {error}")
            raise
        finally:
            node["duration_ms"] = round((time.perf_counter() - started) * 1000, 2)
            _current_node.reset(token)

    @contextmanager
    def turn(self, *, thread_id: str, role: str, mode: str, message: str) -> Iterator[Observation]:
        root: dict[str, Any] = {
            "trace_id": uuid.uuid4().hex,
            "timestamp": datetime.now(UTC).isoformat(),
            "thread_id": thread_id,
            "role": role,
            "mode": mode,
            "input": message,
            "observations": [],
        }
        try:
            with self._node(root) as observation:
                yield observation
        finally:
            with self._path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(root, default=str) + "\n")

    @contextmanager
    def observation(
        self, name: str, kind: ObservationKind, payload: Any = None
    ) -> Iterator[Observation]:
        node = {"name": name, "kind": kind, "input": payload, "observations": []}
        with self._node(node) as observation:
            yield observation

    def close(self) -> None:
        return None


class _LangfuseObservation:
    def __init__(self, span: Any) -> None:
        self._span = span

    def record(
        self,
        *,
        output: Any = None,
        usage: ModelCallRecord | None = None,
        error: str | None = None,
    ) -> None:
        if output is not None:
            self._span.update(output=output)
        if usage is not None:
            self._span.update(
                model=usage.model,
                usage_details={"input": usage.prompt_tokens, "output": usage.completion_tokens},
                cost_details={"total": usage.cost_usd},
            )
        if error is not None:
            self._span.update(level="ERROR", status_message=error)


class LangfuseTracer:
    """Sends one Langfuse trace per turn; nesting follows the active span context."""

    def __init__(self, client: Langfuse) -> None:
        self._client = client

    @contextmanager
    def turn(self, *, thread_id: str, role: str, mode: str, message: str) -> Iterator[Observation]:
        with (
            self._client.start_as_current_observation(
                name="chat_turn", as_type="span", input=message
            ) as span,
            propagate_attributes(session_id=thread_id, metadata={"role": role, "mode": mode}),
        ):
            yield _LangfuseObservation(span)

    @contextmanager
    def observation(
        self, name: str, kind: ObservationKind, payload: Any = None
    ) -> Iterator[Observation]:
        with self._client.start_as_current_observation(
            name=name, as_type=kind, input=payload
        ) as span:
            yield _LangfuseObservation(span)

    def close(self) -> None:
        self._client.flush()


def build_tracer(settings: Settings) -> Tracer:
    """Return the Langfuse tracer when both keys are set, otherwise the JSONL tracer."""
    public_key, secret_key = settings.langfuse_public_key, settings.langfuse_secret_key
    if settings.langfuse_enabled and public_key is not None and secret_key is not None:
        logger.info("tracing to Langfuse at %s", settings.langfuse_host)
        return LangfuseTracer(
            Langfuse(
                public_key=public_key.get_secret_value(),
                secret_key=secret_key.get_secret_value(),
                host=settings.langfuse_host,
            )
        )
    logger.info("Langfuse keys not set; tracing to %s", settings.traces_dir)
    return JsonlTracer(settings.traces_dir)
