from fastapi.testclient import TestClient

from backend.app.api import routes
from backend.app.api.request_limits import FixedWindowRateLimiter
from backend.app.main import app


def test_ask_requests_are_rate_limited(monkeypatch) -> None:
    monkeypatch.setattr(
        routes,
        "request_rate_limiter",
        FixedWindowRateLimiter({"/ask": 1}),
    )
    client = TestClient(app)

    first = client.post(
        "/ask",
        json={"session_id": "missing-session", "question": "First request"},
    )
    second = client.post(
        "/ask",
        json={"session_id": "missing-session", "question": "Second request"},
    )

    assert first.status_code == 409
    assert second.status_code == 429
    assert int(second.headers["Retry-After"]) > 0


def test_upload_rejects_too_many_files_before_processing() -> None:
    client = TestClient(app)
    files = [
        ("files", (f"document-{index}.pdf", b"sample", "application/pdf"))
        for index in range(routes.MAX_UPLOAD_FILES + 1)
    ]

    response = client.post(
        "/upload",
        data={"session_id": "upload-limit-test"},
        files=files,
    )

    assert response.status_code == 413


def test_upload_byte_limit_applies_to_the_complete_request(monkeypatch) -> None:
    monkeypatch.setattr(routes, "MAX_UPLOAD_BYTES", 10)
    client = TestClient(app)
    files = [
        ("files", ("first.pdf", b"123456", "application/pdf")),
        ("files", ("second.pdf", b"abcdef", "application/pdf")),
    ]

    response = client.post(
        "/upload",
        data={"session_id": "byte-limit-test"},
        files=files,
    )

    assert response.status_code == 413
    assert "request limit" in response.json()["detail"]
