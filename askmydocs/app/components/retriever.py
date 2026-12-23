"""Turn a user's question into FAISS search results."""

import numpy as np
from langchain_core.documents import Document

from app.components.embeddings import DEFAULT_MODEL_NAME, embed_chunks
from app.components.vector_store import (
    FAISSVectorStore,
    SearchResult,
    search_vector_store,
)


def retrieve_chunks(
    question: str,
    vector_store: FAISSVectorStore,
    top_k: int = 4,
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[SearchResult]:
    """Find the most relevant stored text chunks for a user's question."""
    if not isinstance(question, str):
        raise TypeError("question must be a string.")
    if not question.strip():
        raise ValueError("question cannot be empty.")

    question_document = Document(page_content=question)
    question_embedding = embed_chunks(
        [question_document],
        model_name=model_name,
    )
    query_vector: np.ndarray = question_embedding[0]

    return search_vector_store(
        vector_store,
        query_embedding=query_vector,
        top_k=top_k,
    )
