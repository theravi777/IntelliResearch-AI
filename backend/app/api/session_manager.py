"""In-memory per-session RAG pipeline storage for the MVP API."""

import asyncio
import threading
from collections.abc import Callable
from dataclasses import dataclass, field

from backend.app.services.rag_pipeline import RAGPipeline


@dataclass
class RAGSession:
    pipeline: RAGPipeline
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionManager:
    """Keep document indexes and conversation state isolated by session ID."""

    def __init__(
        self,
        pipeline_factory: Callable[[], RAGPipeline] = RAGPipeline,
    ) -> None:
        self._pipeline_factory = pipeline_factory
        self._sessions: dict[str, RAGSession] = {}
        self._lock = threading.Lock()

    def get(self, session_id: str) -> RAGSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str) -> RAGSession:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                session = RAGSession(pipeline=self._pipeline_factory())
                self._sessions[session_id] = session
            return session


session_manager = SessionManager()
