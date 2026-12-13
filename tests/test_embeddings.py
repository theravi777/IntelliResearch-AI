import numpy as np

from backend.app.retrieval.embeddings import get_embeddings


def test_local_embedding_generation_and_model_reuse() -> None:
    get_embeddings.cache_clear()

    embeddings = get_embeddings()
    vectors = embeddings.embed_documents(
        [
            "Ada Lovelace was born in London.",
            "Mars is a planet in the Solar System.",
        ]
    )
    query = np.asarray(embeddings.embed_query("Where was Ada Lovelace born?"))

    assert get_embeddings() is embeddings
    assert len(vectors) == 2
    assert len(vectors[0]) == len(vectors[1]) > 0
    assert np.isfinite(np.asarray(vectors)).all()
    assert np.isfinite(query).all()
    assert query @ np.asarray(vectors[0]) > query @ np.asarray(vectors[1])
