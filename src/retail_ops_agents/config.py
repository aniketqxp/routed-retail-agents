from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

RoutingMode = Literal["routed", "baseline"]


class Settings(BaseSettings):
    """Runtime configuration, read from the environment and an optional .env file."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_dsn: str = "postgresql://retail:retail@localhost:5432/retail"
    postgres_readonly_dsn: str = "postgresql://retail_ro:retail_ro@localhost:5432/retail"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("retail-neo4j")
    redis_url: str = "redis://localhost:6379/0"
    mcp_server_url: str = "http://localhost:8001/mcp"
    mcp_bind_host: str = "127.0.0.1"
    mcp_port: int = 8001
    api_url: str = "http://localhost:8000"
    weaviate_host: str = "localhost"
    weaviate_http_port: int = 8080
    weaviate_grpc_port: int = 50051

    data_dir: Path = Path("data")
    results_dir: Path = Path("results")
    traces_dir: Path = Path("traces")
    models_config_path: Path = Path("models.yaml")

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    retrieval_top_k: int = 4
    # Hybrid blend for policy search: 1.0 is vector only, 0.0 is BM25 only. Vector only
    # scored higher than alpha 0.5 on data/retrieval_queries.yaml (DECISIONS.md).
    retrieval_alpha: float = 1.0
    routing_mode: RoutingMode = "routed"
    max_tool_iterations: int = 4
    history_window: int = 6
    cache_ttl_seconds: int = 3600
    # Spacing between evaluation turns, to stay under free-tier requests per minute.
    eval_pause_seconds: float = 2.0

    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None
    ollama_api_base: str | None = None

    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    log_level: str = "INFO"

    @property
    def langfuse_enabled(self) -> bool:
        # An env template with blank values yields empty secrets, not None.
        keys = (self.langfuse_public_key, self.langfuse_secret_key)
        return all(key is not None and key.get_secret_value() for key in keys)


@lru_cache
def get_settings() -> Settings:
    return Settings()
