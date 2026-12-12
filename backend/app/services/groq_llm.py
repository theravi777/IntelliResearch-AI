"""Groq chat model creation and connectivity checking."""

import logging

from groq import APIError
from langchain_groq import ChatGroq

from backend.app.core.config import get_groq_api_key, get_groq_model_name

logger = logging.getLogger(__name__)


class GroqConnectionError(RuntimeError):
    """Raised when a Groq chat request cannot be completed."""


def get_groq_chat_model() -> ChatGroq:
    """Create a LangChain chat model using the local Groq configuration."""
    return ChatGroq(
        api_key=get_groq_api_key(),
        model=get_groq_model_name(),
        temperature=0,
    )


def check_groq_connection() -> str:
    """Send a small request to verify Groq credentials and model availability."""
    model = get_groq_chat_model()
    try:
        response = model.invoke("Reply with exactly: Groq connection OK")
    except APIError as error:
        logger.error("Groq request failed (%s).", type(error).__name__)
        raise GroqConnectionError(
            f"Groq request failed ({type(error).__name__}). "
            "Check your API key, model name, and network connection."
        ) from error

    return str(response.content)
