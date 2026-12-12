import pytest
from langchain_core.messages import AIMessage, HumanMessage

from backend.app.services.conversation_memory import ConversationMemory


def test_history_is_limited_isolated_and_clearable() -> None:
    memory = ConversationMemory(max_turns=1, max_message_chars=12)
    memory.add_turn("session-a", "first question", "first answer")
    memory.add_turn("session-b", "other question", "other answer")
    memory.add_turn("session-a", "second question", "second answer")

    history_a = memory.get_history("session-a")
    history_b = memory.get_history("session-b")

    assert history_a == [
        HumanMessage(content="second quest"),
        AIMessage(content="second answe"),
    ]
    assert history_b == [
        HumanMessage(content="other questi"),
        AIMessage(content="other answer"),
    ]

    memory.clear("session-a")

    assert memory.get_history("session-a") == []
    assert memory.get_history("session-b") == history_b


def test_rejects_empty_session_and_turns() -> None:
    memory = ConversationMemory()

    with pytest.raises(ValueError, match="session_id"):
        memory.get_history(" ")
    with pytest.raises(ValueError, match="question and an answer"):
        memory.add_turn("session-a", "", "answer")
