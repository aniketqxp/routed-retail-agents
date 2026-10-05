import pytest

from retail_ops_agents.config import Settings


def test_settings_read_overrides_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-08: routing mode is configuration, not code."""
    monkeypatch.setenv("ROUTING_MODE", "baseline")
    monkeypatch.setenv("MAX_TOOL_ITERATIONS", "2")

    settings = Settings(_env_file=None)

    assert settings.routing_mode == "baseline"
    assert settings.max_tool_iterations == 2


def test_langfuse_is_disabled_without_both_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-17: tracing falls back to JSONL when Langfuse keys are absent."""
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")

    assert Settings(_env_file=None).langfuse_enabled is False


def test_langfuse_is_disabled_when_keys_are_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    """REQ-17: an unfilled env template does not select the Langfuse tracer."""
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")

    assert Settings(_env_file=None).langfuse_enabled is False
