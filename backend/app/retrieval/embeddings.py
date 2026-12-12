"""Cached local Hugging Face sentence-transformer embeddings."""

from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from backend.app.core.config import get_embedding_model_name


@lru_cache(maxsize=1)
def get_embeddings(
    model_name: str | None = None,
) -> HuggingFaceEmbeddings:
    """Return one cached CPU embedding model instance."""
    resolved_model_name = model_name or get_embedding_model_name()
    return HuggingFaceEmbeddings(
        model_name=resolved_model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
