import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from retail_ops_agents.api.chat_service import ChatService, MissingRoleError, open_chat_service
from retail_ops_agents.api.schemas import ChatRequest, ChatResponse, ThreadResponse
from retail_ops_agents.config import get_settings
from retail_ops_agents.observability.metrics import MetricsSnapshot
from retail_ops_agents.routing.model_router import ModelCallError

logger = logging.getLogger(__name__)


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    async with open_chat_service(settings) as service:
        app.state.chat = service
        yield


def create_app(service: ChatService | None = None) -> FastAPI:
    """Build the API. A supplied service skips the lifespan that connects to backing stores."""
    app = FastAPI(title="retail-ops-agents", lifespan=None if service else _lifespan)
    if service:
        app.state.chat = service

    @app.exception_handler(ModelCallError)
    async def model_unavailable(request: Request, error: ModelCallError) -> JSONResponse:
        logger.error("turn failed, no model available: %s", error)
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(MissingRoleError)
    async def missing_role(request: Request, error: MissingRoleError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request) -> ChatResponse:
        service: ChatService = request.app.state.chat
        return await service.handle_turn(body)

    @app.get("/threads/{thread_id}")
    async def thread(thread_id: str, request: Request) -> ThreadResponse:
        service: ChatService = request.app.state.chat
        messages = await service.thread_messages(thread_id)
        if messages is None:
            raise HTTPException(status_code=404, detail=f"thread '{thread_id}' not found")
        return ThreadResponse(thread_id=thread_id, messages=messages)

    @app.get("/metrics")
    async def metrics(request: Request) -> MetricsSnapshot:
        service: ChatService = request.app.state.chat
        return service.metrics.snapshot()

    return app


app = create_app()
