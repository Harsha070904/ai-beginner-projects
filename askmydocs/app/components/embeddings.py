
"""Create numeric meaning-vectors using FastEmbed and ONNX Runtime."""

from collections.abc import Iterable
from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding
from langchain_core.documents import Document


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_BATCH_SIZE = 8


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> TextEmbedding:
    """Load one embedding model per running Python process."""
    return TextEmbedding(model_name=model_name)


def embed_chunks(
    chunks: Iterable[Document],
    model_name: str = DEFAULT_MODEL_NAME,
) -> np.ndarray:
    """Convert LangChain document chunks into normalized numeric vectors."""

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    if not model_name.strip():
        raise ValueError("model_name cannot be empty.")

    if chunks is None:
        raise TypeError("chunks must be an iterable of LangChain Documents.")

    chunk_list = list(chunks)

    if not chunk_list:
        return np.empty((0, 0), dtype=np.float32)

    texts: list[str] = []

    for index, chunk in enumerate(chunk_list):
        if not isinstance(chunk, Document):
            raise TypeError(f"Chunk {index} is not a LangChain Document.")

        if not isinstance(chunk.page_content, str) or not chunk.page_content.strip():
            raise ValueError(f"Chunk {index} has no text to embed.")

        texts.append(chunk.page_content)

    model = _load_model(model_name)

    embeddings = list(
        model.embed(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
        )
    )

    vectors = np.asarray(embeddings, dtype=np.float32)

    # Normalize vectors so FAISS inner product represents cosine similarity.
    row_lengths = np.linalg.norm(vectors, axis=1, keepdims=True)

    if not np.isfinite(row_lengths).all() or np.any(row_lengths == 0):
        raise ValueError("Every embedding must have a finite, non-zero length.")

    return np.ascontiguousarray(vectors / row_lengths, dtype=np.float32)
