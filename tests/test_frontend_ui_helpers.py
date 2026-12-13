from unittest.mock import Mock

import requests

from frontend.ui_helpers import (
    BACKEND_TIMEOUT_MESSAGE,
    MAX_CONNECTION_WAIT_SECONDS,
    STARTING_BACKEND_MESSAGE,
    BackendCheckResult,
    backend_connection_state,
    check_backend,
    normalize_latex_markdown,
)


def test_normalizes_inline_and_block_latex_delimiters():
    markdown = r"Inline \(E = mc^2\), block \[F = ma\]."

    assert normalize_latex_markdown(markdown) == (
        "Inline $E = mc^2$, block $$F = ma$$."
    )


def test_preserves_markdown_currency_citations_tables_and_code():
    markdown = (
        "Price: $5.00. Citation: [paper.pdf, p. 2].\n\n"
        "| Item | Equation |\n| --- | --- |\n"
        "| `\\(literal\\)` | \\(x^2 = 4\\) |\n\n"
        "```latex\n\\[not rendered\\]\n```\n\n"
        "    \\(also not rendered\\)\n"
    )

    assert normalize_latex_markdown(markdown) == (
        "Price: $5.00. Citation: [paper.pdf, p. 2].\n\n"
        "| Item | Equation |\n| --- | --- |\n"
        "| `\\(literal\\)` | $x^2 = 4$ |\n\n"
        "```latex\n\\[not rendered\\]\n```\n\n"
        "    \\(also not rendered\\)\n"
    )


def test_leaves_unmatched_or_unbalanced_latex_unchanged():
    markdown = r"Open \(x + 1 and malformed \(\frac{1}{2\)."

    assert normalize_latex_markdown(markdown) == markdown


def test_health_check_retries_temporary_network_errors(monkeypatch):
    def raise_timeout(*_args, **_kwargs):
        raise requests.Timeout()

    monkeypatch.setattr(requests, "get", raise_timeout)

    result = check_backend("https://backend.example")

    assert result.connected is False
    assert result.retryable is True


def test_health_check_does_not_retry_persistent_http_errors(monkeypatch):
    response = Mock(ok=False, status_code=404)
    monkeypatch.setattr(
        requests,
        "get",
        lambda *_args, **_kwargs: response,
    )

    result = check_backend("https://backend.example")

    assert result.connected is False
    assert result.retryable is False
    assert "HTTP 404" in result.message


def test_health_check_accepts_successful_health_response(monkeypatch):
    response = Mock(ok=True, status_code=200)
    monkeypatch.setattr(requests, "get", lambda *_args, **_kwargs: response)

    result = check_backend("https://backend.example")

    assert result.connected is True
    assert result.retryable is False


def test_connection_state_times_out_after_maximum_wait():
    result = BackendCheckResult(False, True, "Backend unavailable")

    online, retrying, message = backend_connection_state(
        result,
        started_at=10.0,
        now=10.0 + MAX_CONNECTION_WAIT_SECONDS - 1,
    )
    assert (online, retrying, message) == (
        False,
        True,
        STARTING_BACKEND_MESSAGE,
    )

    online, retrying, message = backend_connection_state(
        result,
        started_at=10.0,
        now=10.0 + MAX_CONNECTION_WAIT_SECONDS,
    )
    assert (online, retrying, message) == (
        False,
        False,
        BACKEND_TIMEOUT_MESSAGE,
    )
