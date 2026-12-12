"""Bounded in-memory conversation histories isolated by session identifier."""

import threading
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


@dataclass(frozen=True)
class ConversationTurn:
    question: str
    answer: str


class ConversationMemory:
    """Keep recent turns per session, with bounded message lengths."""

    def __init__(
        self,
        max_turns: int = 4,
        max_message_chars: int = 2000,
    ) -> None:
        if max_turns <= 0:
            raise ValueError("max_turns must be greater than zero.")
        if max_message_chars <= 0:
            raise ValueError("max_message_chars must be greater than zero.")
        self._max_turns = max_turns
        self._max_message_chars = max_message_chars
        self._sessions: dict[str, list[ConversationTurn]] = {}
        self._lock = threading.RLock()

    def get_history(self, session_id: str) -> list[BaseMessage]:
        """Return a copy of recent turns as LangChain chat messages."""
        self._validate_session_id(session_id)
        with self._lock:
            turns = list(self._sessions.get(session_id, []))
        messages: list[BaseMessage] = []
        for turn in turns:
            messages.extend(
                [
                    HumanMessage(content=turn.question),
                    AIMessage(content=turn.answer),
                ]
            )
        return messages

    def add_turn(self, session_id: str, question: str, answer: str) -> None:
        """Add a turn and discard older turns beyond configured limits."""
        self._validate_session_id(session_id)
        if not question.strip() or not answer.strip():
            raise ValueError("Conversation turns require a question and an answer.")

        turn = ConversationTurn(
            question=question[: self._max_message_chars],
            answer=answer[: self._max_message_chars],
        )
        with self._lock:
            turns = self._sessions.setdefault(session_id, [])
            turns.append(turn)
            del turns[:-self._max_turns]

    def clear(self, session_id: str) -> None:
        """Delete all history for one session without affecting other sessions."""
        self._validate_session_id(session_id)
        with self._lock:
            self._sessions.pop(session_id, None)

    @staticmethod
    def _validate_session_id(session_id: str) -> None:
        if not session_id.strip():
            raise ValueError("session_id must not be empty.")
