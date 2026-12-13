import time
from unittest.mock import Mock

from backend.app.api.session_manager import SessionManager
from backend.app.services.rag_pipeline import RAGPipeline


def test_inactive_session_is_removed_on_next_access() -> None:
    manager = SessionManager(
        pipeline_factory=Mock(spec=RAGPipeline),
        session_ttl_seconds=30,
    )
    session = manager.get_or_create("inactive-session")
    session.last_accessed_at = time.monotonic() - 31

    assert manager.get("inactive-session") is None
    assert manager.get_or_create("inactive-session") is not session
