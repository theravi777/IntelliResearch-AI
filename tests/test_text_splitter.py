import pytest
from langchain_core.documents import Document

from backend.app.ingestion.text_splitter import split_documents


def test_splits_to_configured_size_with_overlap_and_metadata() -> None:
    text = "0123456789abcdef" * 200
    document = Document(
        page_content=text,
        metadata={"source": "report.pdf", "page_number": 7},
    )

    chunks = split_documents([document])

    assert len(chunks) > 1
    assert all(len(chunk.page_content) <= 1000 for chunk in chunks)
    assert chunks[0].page_content[-200:] == chunks[1].page_content[:200]
    assert all(
        chunk.metadata["source"] == "report.pdf"
        and chunk.metadata["page_number"] == 7
        for chunk in chunks
    )
    assert all("start_index" in chunk.metadata for chunk in chunks)


def test_chunk_parameters_are_configurable_and_validated() -> None:
    document = Document(page_content="one two three four five")

    chunks = split_documents([document], chunk_size=10, chunk_overlap=2)

    assert all(len(chunk.page_content) <= 10 for chunk in chunks)
    with pytest.raises(ValueError):
        split_documents([document], chunk_size=10, chunk_overlap=10)
