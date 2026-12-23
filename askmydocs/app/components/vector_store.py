"""Store text-chunk vectors in FAISS and search them by similarity."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import faiss
import numpy as np
from langchain_core.documents import Document


@dataclass
class FAISSVectorStore:
    """A FAISS index paired with the documents in the same row order."""

    index: faiss.Index
    documents: list[Document]
    embedding_dimension: int


@dataclass(frozen=True)
class SearchResult:
    """A matching document and its cosine-similarity score."""

    document: Document
    score: float


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    """Make every vector length one so inner product means cosine similarity."""
    row_lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(row_lengths).all() or np.any(row_lengths == 0):
        raise ValueError("Every embedding must have a finite, non-zero length.")
    return np.ascontiguousarray(vectors / row_lengths, dtype=np.float32)


def create_vector_store(
    chunks: Iterable[Document],
    embeddings: Sequence[Sequence[float]] | np.ndarray,
) -> FAISSVectorStore:
    """Create an in-memory FAISS index for chunks and their embeddings.

    Embedding row ``i`` is stored beside document ``i``. Keep the chunks and
    embeddings in the same order when calling this function.
    """
    if chunks is None:
        raise TypeError("chunks must be an iterable of LangChain Documents.")

    documents = list(chunks)
    if not documents:
        raise ValueError("Cannot create a FAISS vector store without chunks.")

    for index, document in enumerate(documents):
        if not isinstance(document, Document):
            raise TypeError(f"Chunk {index} is not a LangChain Document.")

    try:
        vector_rows = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("embeddings must be a rectangular numeric matrix.") from error

    if vector_rows.ndim != 2:
        raise ValueError("embeddings must be a 2D array with one row per chunk.")
    if vector_rows.shape[0] != len(documents):
        raise ValueError("There must be exactly one embedding row per chunk.")
    if vector_rows.shape[1] == 0:
        raise ValueError("Embedding vectors must have at least one number.")
    if not np.isfinite(vector_rows).all():
        raise ValueError("Embedding vectors must contain only finite numbers.")

    normalized_rows = _normalise_rows(vector_rows)
    dimension = normalized_rows.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(normalized_rows)

    return FAISSVectorStore(
        index=index,
        documents=documents,
        embedding_dimension=dimension,
    )


def search_vector_store(
    vector_store: FAISSVectorStore,
    query_embedding: Sequence[float] | np.ndarray,
    top_k: int = 4,
) -> list[SearchResult]:
    """Return up to ``top_k`` documents closest to a single query vector."""
    if not isinstance(vector_store, FAISSVectorStore):
        raise TypeError("vector_store must be a FAISSVectorStore.")
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise TypeError("top_k must be an integer.")
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if query_embedding is None:
        raise TypeError("query_embedding must contain one numeric vector.")

    try:
        query_vector = np.asarray(query_embedding, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise ValueError("query_embedding must contain numeric values.") from error

    if query_vector.ndim == 2 and query_vector.shape[0] == 1:
        query_vector = query_vector[0]
    if query_vector.ndim != 1:
        raise ValueError("query_embedding must be a single 1D vector.")
    if query_vector.shape[0] != vector_store.embedding_dimension:
        raise ValueError(
            "The query embedding dimension must match the stored embeddings."
        )
    if not np.isfinite(query_vector).all():
        raise ValueError("query_embedding must contain only finite numbers.")

    query_length = np.linalg.norm(query_vector)
    if not np.isfinite(query_length) or query_length == 0:
        raise ValueError("query_embedding must have a finite, non-zero length.")

    normalized_query = np.ascontiguousarray(
        (query_vector / query_length).reshape(1, -1),
        dtype=np.float32,
    )
    result_count = min(top_k, len(vector_store.documents))
    scores, row_ids = vector_store.index.search(normalized_query, result_count)

    return [
        SearchResult(
            document=vector_store.documents[int(row_id)],
            score=float(score),
        )
        for row_id, score in zip(row_ids[0], scores[0])
        if row_id >= 0
    ]
