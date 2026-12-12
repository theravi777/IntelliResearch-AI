from types import SimpleNamespace

import pytest

from backend.app.core.config import get_groq_api_key, get_groq_model_name
from backend.app.services import groq_llm
from backend.app.services.groq_llm import GroqConnectionError


def test_groq_configuration_uses_environment_variables(monkeypatch) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")

    assert get_groq_api_key() == "local-test-key"
    assert get_groq_model_name() == "openai/gpt-oss-120b"


def test_missing_groq_key_is_reported(monkeypatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    with pytest.raises(ValueError, match="GROQ_API_KEY is not configured"):
        get_groq_api_key()


def test_chat_model_factory_uses_env_configuration(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_chat_groq(**kwargs) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setenv("GROQ_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(groq_llm, "ChatGroq", fake_chat_groq)

    groq_llm.get_groq_chat_model()

    assert captured == {
        "api_key": "local-test-key",
        "model": "openai/gpt-oss-120b",
        "temperature": 0,
    }


def test_connection_check_reports_api_errors(monkeypatch) -> None:
    from groq import APIConnectionError
    import httpx

    class FailingChatModel:
        def invoke(self, prompt: str) -> None:
            raise APIConnectionError(request=httpx.Request("POST", "https://api.groq.com"))

    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(groq_llm, "ChatGroq", lambda **kwargs: FailingChatModel())

    with pytest.raises(GroqConnectionError, match="APIConnectionError"):
        groq_llm.check_groq_connection()


def test_connection_check_returns_response(monkeypatch) -> None:
    class WorkingChatModel:
        def invoke(self, prompt: str) -> SimpleNamespace:
            return SimpleNamespace(content="Groq connection OK")

    monkeypatch.setenv("GROQ_API_KEY", "local-test-key")
    monkeypatch.setattr(groq_llm, "ChatGroq", lambda **kwargs: WorkingChatModel())

    assert groq_llm.check_groq_connection() == "Groq connection OK"
