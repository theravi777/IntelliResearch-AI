"""Presentation and connection helpers for the Streamlit frontend."""

from dataclasses import dataclass
import re

import requests

HEALTH_CHECK_TIMEOUT = (2, 2)
CONNECTION_RETRY_INTERVAL_SECONDS = 5
MAX_CONNECTION_WAIT_SECONDS = 120
STARTING_BACKEND_MESSAGE = (
    "Starting AI services. The server is waking up. Please wait..."
)
BACKEND_TIMEOUT_MESSAGE = (
    "The backend did not start within 120 seconds. Check the backend URL and "
    "service, then retry the connection."
)

_TEMPORARY_HTTP_STATUSES = {502, 503, 504}
_CODE_SEGMENTS = re.compile(
    r"(?m)^[ \t]{0,3}(`{3,}|~{3,})[^\n]*\n[\s\S]*?^[ \t]{0,3}\1[ \t]*$"
    r"|(`+)[^`\n]*?\2|^[ \t]{4,}[^\n]*(?:\n|$)"
)
_BLOCK_LATEX = re.compile(r"(?<!\\)\\\[(.+?)(?<!\\)\\\]", re.DOTALL)
_INLINE_LATEX = re.compile(r"(?<!\\)\\\((.+?)(?<!\\)\\\)", re.DOTALL)


@dataclass(frozen=True)
class BackendCheckResult:
    connected: bool
    retryable: bool
    message: str


def check_backend(api_url: str) -> BackendCheckResult:
    try:
        response = requests.get(
            f"{api_url}/health",
            timeout=HEALTH_CHECK_TIMEOUT,
        )
    except (requests.Timeout, requests.ConnectionError):
        return BackendCheckResult(False, True, "Backend is temporarily unavailable.")
    except (
        requests.InvalidURL,
        requests.InvalidSchema,
        requests.MissingSchema,
    ):
        return BackendCheckResult(
            False,
            False,
            "Invalid backend URL. Check the URL in Advanced settings.",
        )
    except requests.RequestException:
        return BackendCheckResult(
            False,
            False,
            "Could not check the backend. Verify the backend URL and service.",
        )

    if response.status_code in _TEMPORARY_HTTP_STATUSES:
        return BackendCheckResult(False, True, "Backend is starting.")
    if not response.ok:
        return BackendCheckResult(
            False,
            False,
            f"Backend returned HTTP {response.status_code}. "
            "Check the backend URL and service.",
        )
    return BackendCheckResult(True, False, "Backend connected")


def backend_connection_state(
    result: BackendCheckResult,
    started_at: float,
    now: float,
) -> tuple[bool, bool, str]:
    if result.connected:
        return True, False, "Backend connected"
    if not result.retryable:
        return False, False, result.message
    if max(0.0, now - started_at) < MAX_CONNECTION_WAIT_SECONDS:
        return False, True, STARTING_BACKEND_MESSAGE
    return False, False, BACKEND_TIMEOUT_MESSAGE


def normalize_latex_markdown(markdown: str) -> str:
    code_segments: list[str] = []

    def preserve_code(match: re.Match[str]) -> str:
        code_segments.append(match.group())
        return f"\x00LATEX_CODE_{len(code_segments) - 1}\x00"

    def replace_inline_math(match: re.Match[str]) -> str:
        expression = match.group(1).strip()
        if not _has_balanced_braces(expression):
            return match.group()
        return f"${expression}$"

    def replace_block_math(match: re.Match[str]) -> str:
        expression = match.group(1).strip()
        if not _has_balanced_braces(expression):
            return match.group()
        return f"$${expression}$$"

    normalized = _CODE_SEGMENTS.sub(preserve_code, markdown)
    normalized = _BLOCK_LATEX.sub(replace_block_math, normalized)
    normalized = _INLINE_LATEX.sub(replace_inline_math, normalized)
    for index, code in enumerate(code_segments):
        normalized = normalized.replace(f"\x00LATEX_CODE_{index}\x00", code)
    return normalized


def _has_balanced_braces(expression: str) -> bool:
    depth = 0
    escaped = False
    for character in expression:
        if escaped:
            escaped = False
            continue
        if character == "\\":
            escaped = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0
