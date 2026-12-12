from backend.app.services.rag_pipeline import RAGResponse, SummaryResponse
from scripts import rag_cli


class FakePipeline:
    def __init__(self, *, retrieval_k: int) -> None:
        self.retrieval_k = retrieval_k
        self.asked = []
        self.summarized = []
        self.cleared = []

    def ingest_pdfs(self, pdfs, *, persist_to=None) -> int:
        self.pdfs = pdfs
        return 2

    def ask(self, question, *, session_id, answer_mode) -> RAGResponse:
        self.asked.append((question, session_id, answer_mode))
        return RAGResponse(
            answer="Grounded answer.",
            sources=[],
            document_names=[],
            page_numbers=[],
            response_time_seconds=0.1,
            session_id=session_id,
        )

    def summarize_documents(self, names=None, *, summary_mode) -> SummaryResponse:
        self.summarized.append((names, summary_mode))
        return SummaryResponse(
            summary="Short document summary.",
            sources=[],
            document_names=[],
            page_numbers=[],
            response_time_seconds=0.1,
        )

    def clear_history(self, session_id) -> None:
        self.cleared.append(session_id)


def test_cli_supports_questions_modes_summaries_and_clear(
    monkeypatch,
    capsys,
) -> None:
    commands = iter(
        [
            ":mode detailed",
            "What does the report say?",
            ":summary report.pdf",
            ":summary-all",
            ":clear",
            ":quit",
        ]
    )
    instance = None

    def create_pipeline(*, retrieval_k: int):
        nonlocal instance
        instance = FakePipeline(retrieval_k=retrieval_k)
        return instance

    monkeypatch.setattr(rag_cli, "RAGPipeline", create_pipeline)
    monkeypatch.setattr("builtins.input", lambda prompt: next(commands))

    result = rag_cli.main(["report.pdf", "--retrieval-k", "3"])

    output = capsys.readouterr().out
    assert result == 0
    assert instance is not None
    assert instance.retrieval_k == 3
    assert instance.asked[0][0:1] == ("What does the report say?",)
    assert instance.asked[0][2] == "detailed"
    assert instance.summarized == [
        (["report.pdf"], "detailed"),
        (None, "detailed"),
    ]
    assert instance.cleared == [instance.asked[0][1]]
    assert "Grounded answer." in output
    assert "Short document summary." in output
