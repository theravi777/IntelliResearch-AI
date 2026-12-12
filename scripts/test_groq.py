"""Verify that the configured Groq API key and model can make a chat request."""

import sys

from backend.app.core.config import get_groq_model_name
from backend.app.services.groq_llm import GroqConnectionError, check_groq_connection


def main() -> int:
    try:
        response = check_groq_connection()
    except (ValueError, GroqConnectionError) as error:
        print(f"Groq connectivity check failed: {error}", file=sys.stderr)
        return 1

    print(f"Groq connection successful (model: {get_groq_model_name()}).")
    if response:
        print(f"Response: {response}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
