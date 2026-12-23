
"""Create normalized vectors using FastEmbed and ONNX Runtime."""

from collections.abc import Iterable, Iterator
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding
from langchain_core.documents import Document


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 8


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> TextEmbedding:
    """Load one embedding model per running Python process."""
    return TextEmbedding(model_name=model_name, threads=1)


def embed_chunks(
    chunks: Iterable[Document],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> np.ndarray:
    """Convert chunks into one normalized array for compatibility callers.

    Large document collections should use :func:`iter_embedding_batches` so
    embeddings can be added to an index without retaining the full matrix.
    """
    vector_batches = [
        vectors
        for _, vectors in iter_embedding_batches(
            chunks,
            model_name=model_name,
            batch_size=batch_size,
        )
    ]
    if not vector_batches:
        return np.empty((0, 0), dtype=np.float32)
    if len(vector_batches) == 1:
        return vector_batches[0]
    return np.ascontiguousarray(
        np.concatenate(vector_batches, axis=0),
        dtype=np.float32,
    )


def iter_embedding_batches(
    chunks: Iterable[Document],
    model_name: str = DEFAULT_MODEL_NAME,
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> Iterator[tuple[list[Document], np.ndarray]]:
    """Yield validated, normalized embedding arrays for bounded chunk batches."""
    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")
    if not model_name.strip():
        raise ValueError("model_name cannot be empty.")
    if chunks is None:
        raise TypeError("chunks must be an iterable of LangChain Documents.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    def batches() -> Iterator[list[Document]]:
        batch: list[Document] = []
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, Document):
                raise TypeError(f"Chunk {index} is not a LangChain Document.")
            if (
                not isinstance(chunk.page_content, str)
                or not chunk.page_content.strip()
            ):
                raise ValueError(f"Chunk {index} has no text to embed.")
            batch.append(chunk)
            if len(batch) == batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    model: TextEmbedding | None = None
    expected_dimension: int | None = None

    for document_batch in batches():
        if model is None:
            model = _load_model(model_name)
        try:
            embeddings = list(
                model.embed(
                    [document.page_content for document in document_batch],
                    batch_size=batch_size,
                )
            )
            vectors = np.asarray(embeddings, dtype=np.float32)
        except (TypeError, ValueError) as error:
            raise ValueError("FastEmbed returned invalid embedding data.") from error

        if vectors.ndim != 2 or vectors.shape[0] != len(document_batch):
            raise ValueError(
                "FastEmbed must return one 2D embedding vector per chunk."
            )
        if vectors.shape[1] == 0:
            raise ValueError("Embedding vectors must have at least one dimension.")
        if expected_dimension is None:
            expected_dimension = vectors.shape[1]
        elif vectors.shape[1] != expected_dimension:
            raise ValueError("FastEmbed returned inconsistent embedding dimensions.")
        if not np.isfinite(vectors).all():
            raise ValueError("Embedding vectors must contain only finite numbers.")

        row_lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(row_lengths).all() or np.any(row_lengths == 0):
            raise ValueError("Every embedding must have a finite, non-zero length.")

        yield document_batch, np.ascontiguousarray(
            vectors / row_lengths,
            dtype=np.float32,
        )
