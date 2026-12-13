"""Cached local FastEmbed sentence-transformer embeddings."""

from functools import lru_cache

from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings

from backend.app.core.config import get_embedding_model_name

EMBEDDING_BATCH_SIZE = 8


class FastEmbedEmbeddings(Embeddings):
    """Adapt FastEmbed output to LangChain's embedding interface."""

    def __init__(self, model_name: str) -> None:
        self._model = TextEmbedding(model_name=model_name, threads=1)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [
            vector.tolist()
            for vector in self._model.embed(texts, batch_size=EMBEDDING_BATCH_SIZE)
        ]

    def embed_query(self, text: str) -> list[float]:
        return next(self._model.embed([text], batch_size=1)).tolist()


@lru_cache(maxsize=1)
def get_embeddings(
    model_name: str | None = None,
) -> FastEmbedEmbeddings:
    """Return one cached CPU ONNX embedding model instance."""
    resolved_model_name = model_name or get_embedding_model_name()
    return FastEmbedEmbeddings(model_name=resolved_model_name)
