"""FAISS index creation, safe local persistence, and semantic search."""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from backend.app.retrieval.embeddings import get_embeddings

logger = logging.getLogger(__name__)
DEFAULT_RETRIEVAL_COUNT = 5
INDEX_FILENAME = "index.faiss"
DOCUMENTS_FILENAME = "documents.json"


@dataclass
class FAISSVectorStore:
    """FAISS cosine-similarity index paired with LangChain documents."""

    _index: faiss.Index
    _documents: list[Document]
    _embeddings: Embeddings

    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        embeddings: Embeddings,
    ) -> "FAISSVectorStore":
        if not documents:
            raise ValueError("Cannot create a vector store without document chunks.")

        vectors = np.asarray(
            embeddings.embed_documents([document.page_content for document in documents]),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(documents):
            raise ValueError("Embedding model returned an invalid document matrix.")
        if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
            raise ValueError("Embedding model returned empty or non-finite vectors.")

        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        return cls(index, list(documents), embeddings)

    def similarity_search(
        self,
        query: str,
        k: int = DEFAULT_RETRIEVAL_COUNT,
    ) -> list[Document]:
        """Return documents ordered by descending cosine similarity."""
        return [
            document
            for document, _ in self.similarity_search_with_score(query, k=k)
        ]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = DEFAULT_RETRIEVAL_COUNT,
    ) -> list[tuple[Document, float]]:
        """Return documents and cosine similarity scores in [-1, 1]."""
        if not query.strip():
            raise ValueError("Search query must not be empty.")
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        vector = np.asarray(self._embeddings.embed_query(query), dtype=np.float32)
        if vector.ndim != 1 or vector.shape[0] != self._index.d:
            raise ValueError("Embedding model returned a query vector of invalid size.")
        if not np.isfinite(vector).all():
            raise ValueError("Embedding model returned a non-finite query vector.")

        query_vector = vector.reshape(1, -1)
        faiss.normalize_L2(query_vector)
        scores, indices = self._index.search(
            query_vector,
            min(k, len(self._documents)),
        )
        return [
            (self._documents[index], float(scores[0][position]))
            for position, index in enumerate(indices[0])
            if 0 <= index < len(self._documents)
        ]

    def save_local(self, directory: str | Path) -> None:
        """Persist the native FAISS index and document data as JSON."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(target / INDEX_FILENAME))

        payload: list[dict[str, Any]] = [
            {"page_content": document.page_content, "metadata": document.metadata}
            for document in self._documents
        ]
        with (target / DOCUMENTS_FILENAME).open("w", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False)
        logger.info("Saved FAISS index to %s.", target)

    @classmethod
    def load_local(
        cls,
        directory: str | Path,
        embeddings: Embeddings,
        *,
        trusted: bool = False,
    ) -> "FAISSVectorStore":
        """Load a verified local index; untrusted binary indexes are rejected."""
        if not trusted:
            raise ValueError(
                "Only load FAISS indexes from trusted local sources; "
                "pass trusted=True after verifying the index files."
            )

        target = Path(directory)
        index_path = target / INDEX_FILENAME
        documents_path = target / DOCUMENTS_FILENAME
        if not target.is_dir() or not index_path.is_file() or not documents_path.is_file():
            raise FileNotFoundError(f"Incomplete FAISS index in directory: {target}")

        index = faiss.read_index(str(index_path))
        with documents_path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        if not isinstance(payload, list):
            raise ValueError("FAISS document metadata file has an invalid format.")

        documents = [
            Document(page_content=item["page_content"], metadata=item["metadata"])
            for item in payload
            if isinstance(item, dict)
            and isinstance(item.get("page_content"), str)
            and isinstance(item.get("metadata"), dict)
        ]
        if len(documents) != len(payload) or index.ntotal != len(documents):
            raise ValueError("FAISS index and document metadata are inconsistent.")
        if index.d <= 0 or index.ntotal == 0:
            raise ValueError("FAISS index contains no searchable vectors.")

        return cls(index, documents, embeddings)


def create_vector_store(
    documents: list[Document],
    embeddings: Embeddings | None = None,
) -> FAISSVectorStore:
    """Build a FAISS index from document chunks."""
    return FAISSVectorStore.from_documents(documents, embeddings or get_embeddings())


def save_vector_store(
    vector_store: FAISSVectorStore,
    directory: str | Path,
) -> None:
    """Persist a vector store to a local directory."""
    vector_store.save_local(directory)


def load_vector_store(
    directory: str | Path,
    embeddings: Embeddings | None = None,
    *,
    trusted: bool = False,
) -> FAISSVectorStore:
    """Load a verified, trusted local vector store."""
    if not trusted:
        raise ValueError(
            "Only load FAISS indexes from trusted local sources; "
            "pass trusted=True after verifying the index files."
        )
    return FAISSVectorStore.load_local(
        directory,
        embeddings or get_embeddings(),
        trusted=trusted,
    )


def search_similar_documents(
    vector_store: FAISSVectorStore,
    query: str,
    k: int = DEFAULT_RETRIEVAL_COUNT,
) -> list[Document]:
    """Return the top-k semantically relevant chunks for a non-empty query."""
    return vector_store.similarity_search(query, k=k)


def search_similar_documents_with_scores(
    vector_store: FAISSVectorStore,
    query: str,
    k: int = DEFAULT_RETRIEVAL_COUNT,
) -> list[tuple[Document, float]]:
    """Return top-k documents with cosine similarity; higher scores are closer."""
    return vector_store.similarity_search_with_score(query, k=k)
