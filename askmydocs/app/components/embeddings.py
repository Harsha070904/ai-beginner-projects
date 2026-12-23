"""Create numeric meaning-vectors for LangChain text chunks."""

from collections.abc import Iterable
from functools import lru_cache

import numpy as np
from langchain_core.documents import Document
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    """Load each selected embedding model once per running Python process."""
    return SentenceTransformer(model_name)


def embed_chunks(
    chunks: Iterable[Document],
    model_name: str = DEFAULT_MODEL_NAME,
) -> np.ndarray:
    """Turn LangChain text chunks into a two-dimensional array of vectors.

    The array has one row per chunk. An empty chunk collection returns an
    empty (0, 0) array without downloading or loading a model.
    """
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
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)
