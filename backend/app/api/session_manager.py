"""In-memory per-session RAG pipeline storage for the MVP API."""

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

from backend.app.services.rag_pipeline import RAGPipeline

DEFAULT_SESSION_TTL_SECONDS = 30 * 60


@dataclass
class RAGSession:
    pipeline: RAGPipeline
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    last_accessed_at: float = field(default_factory=monotonic)


class SessionManager:
    """Keep document indexes and conversation state isolated by session ID."""

    def __init__(
        self,
        pipeline_factory: Callable[[], RAGPipeline] = RAGPipeline,
        session_ttl_seconds: float = DEFAULT_SESSION_TTL_SECONDS,
    ) -> None:
        if session_ttl_seconds <= 0:
            raise ValueError("session_ttl_seconds must be greater than zero.")
        self._pipeline_factory = pipeline_factory
        self._session_ttl_seconds = session_ttl_seconds
        self._sessions: dict[str, RAGSession] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> RAGSession | None:
        with self._lock:
            self._remove_expired_sessions()
            session = self._sessions.get(session_id)
            if session is not None:
                session.last_accessed_at = monotonic()
            return session

    def get_or_create(self, session_id: str) -> RAGSession:
        with self._lock:
            self._remove_expired_sessions()
            session = self._sessions.get(session_id)
            if session is None:
                session = RAGSession(pipeline=self._pipeline_factory())
                self._sessions[session_id] = session
            else:
                session.last_accessed_at = monotonic()
            return session

    def _remove_expired_sessions(self) -> None:
        now = monotonic()
        expired_session_ids = [
            session_id
            for session_id, session in self._sessions.items()
            if now - session.last_accessed_at >= self._session_ttl_seconds
            and not session.lock.locked()
        ]
        for session_id in expired_session_ids:
            del self._sessions[session_id]


session_manager = SessionManager()
