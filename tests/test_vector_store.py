import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.retrieval.vector_store import (
    create_vector_store,
    load_vector_store,
    save_vector_store,
    search_similar_documents,
)


class KeywordEmbeddings(Embeddings):
    """Tiny deterministic embedding fixture for offline FAISS tests."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        lowered = text.lower()
        return [
            float("orchid" in lowered),
            float("database" in lowered),
            float("ocean" in lowered),
        ]


def sample_documents() -> list[Document]:
    topics = ["orchid", "database", "ocean", "orchid", "database", "ocean", "orchid"]
    return [
        Document(
            page_content=f"{topic} research note {index}",
            metadata={"source": f"paper-{index}.pdf", "page_number": index + 1},
        )
        for index, topic in enumerate(topics)
    ]


def test_similarity_search_returns_top_five_with_metadata() -> None:
    store = create_vector_store(sample_documents(), KeywordEmbeddings())

    results = search_similar_documents(store, "orchid")

    assert len(results) == 5
    assert all("orchid" in result.page_content for result in results[:3])
    assert results[0].metadata["source"] in {
        "paper-0.pdf",
        "paper-3.pdf",
        "paper-6.pdf",
    }
    assert results[0].metadata["page_number"] in {1, 4, 7}


def test_vector_store_persistence_requires_explicit_trust(tmp_path) -> None:
    embeddings = KeywordEmbeddings()
    store = create_vector_store(sample_documents(), embeddings)
    save_vector_store(store, tmp_path / "index")

    with pytest.raises(ValueError, match="trusted local sources"):
        load_vector_store(tmp_path / "index", embeddings)

    restored = load_vector_store(tmp_path / "index", embeddings, trusted=True)
    results = search_similar_documents(restored, "database", k=1)

    assert results[0].metadata["source"] in {"paper-1.pdf", "paper-4.pdf"}
    assert results[0].metadata["page_number"] in {2, 5}


def test_rejects_invalid_search_input() -> None:
    store = create_vector_store(sample_documents(), KeywordEmbeddings())

    with pytest.raises(ValueError, match="must not be empty"):
        search_similar_documents(store, " ")
    with pytest.raises(ValueError, match="greater than zero"):
        search_similar_documents(store, "orchid", k=0)
