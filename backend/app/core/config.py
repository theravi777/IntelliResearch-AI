"""Environment-backed settings for external services."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

load_dotenv(PROJECT_ROOT / ".env", override=False)


def get_groq_api_key() -> str:
    """Return the configured Groq key without exposing it in logs."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env "
            "and add your key."
        )
    return api_key


def get_groq_model_name() -> str:
    """Return the configured Groq model name."""
    return os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL


def get_embedding_model_name() -> str:
    """Return the configured local Hugging Face embedding model name."""
    return (
        os.getenv("HF_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
        or DEFAULT_EMBEDDING_MODEL
    )
