"""Connect PDF processing, retrieval, and grounded answer generation."""

import os
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from langchain_core.documents import Document

from app.components.embeddings import DEFAULT_MODEL_NAME, embed_chunks
from app.components.llm import generate_answer
from app.components.pdf_loader import PDFDocument, PDFSource, load_pdf
from app.components.retriever import retrieve_chunks
from app.components.text_splitter import split_document
from app.components.vector_store import (
    FAISSVectorStore,
    SearchResult,
    create_vector_store,
)


class EmptyDocumentError(ValueError):
    """Raised when a valid PDF contains no extractable text to search."""


@dataclass(frozen=True)
class ProcessedDocuments:
    """Reusable index and summary information for processed PDF documents."""

    vector_store: FAISSVectorStore
    document_names: tuple[str, ...]
    chunk_count: int


@dataclass(frozen=True)
class SourceReference:
    """A retrieved passage with its original document and page citation."""

    source: str
    page_number: int | str | None
    passage: str
    similarity_score: float


@dataclass(frozen=True)
class RAGResponse:
    """A generated answer and the passages retrieved to support it."""

    answer: str
    sources: list[SourceReference]


def _normalise_pdf_sources(
    pdf_sources: PDFSource | Iterable[PDFSource],
) -> list[PDFSource]:
    """Convert one PDF or a collection of PDFs into a validated list."""
    is_single_path = isinstance(pdf_sources, (str, os.PathLike))
    is_single_file = callable(getattr(pdf_sources, "read", None))
    if is_single_path or is_single_file:
        sources = [pdf_sources]
    else:
        if pdf_sources is None:
            raise TypeError("pdf_sources must contain one or more PDF files.")
        try:
            sources = list(pdf_sources)
        except TypeError as error:
            raise TypeError(
                "pdf_sources must be a PDF path, uploaded file, or iterable of them."
            ) from error

    if not sources:
        raise ValueError("Provide at least one PDF to process.")

    for source in sources:
        is_path = isinstance(source, (str, os.PathLike))
        is_file = callable(getattr(source, "read", None))
        if not (is_path or is_file):
            raise TypeError("Each PDF source must be a file path or uploaded file.")

    return sources


def process_pdfs(
    pdf_sources: PDFSource | Iterable[PDFSource],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    embedding_model_name: str = DEFAULT_MODEL_NAME,
) -> ProcessedDocuments:
    """Load PDFs once, split their pages, embed chunks, and build a FAISS index."""
    sources = _normalise_pdf_sources(pdf_sources)
    all_chunks: list[Document] = []
    document_names: list[str] = []

    for source in sources:
        pdf_document: PDFDocument = load_pdf(source)
        chunks = split_document(
            pdf_document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        if not chunks:
            raise EmptyDocumentError(
                f"'{pdf_document.name}' has no extractable text to search."
            )

        document_names.append(pdf_document.name)
        all_chunks.extend(chunks)

    embeddings: np.ndarray = embed_chunks(
        all_chunks,
        model_name=embedding_model_name,
    )
    vector_store = create_vector_store(all_chunks, embeddings)

    return ProcessedDocuments(
        vector_store=vector_store,
        document_names=tuple(document_names),
        chunk_count=len(all_chunks),
    )


def ask_question(
    question: str,
    processed_documents: ProcessedDocuments,
    top_k: int = 4,
) -> RAGResponse:
    """Retrieve supporting chunks and ask Groq to answer from those chunks."""
    if not isinstance(processed_documents, ProcessedDocuments):
        raise TypeError("processed_documents must come from process_pdfs().")

    retrieved_chunks = retrieve_chunks(
        question,
        processed_documents.vector_store,
        top_k=top_k,
    )
    answer = generate_answer(question, retrieved_chunks)

    sources = [
        SourceReference(
            source=str(result.document.metadata.get("source") or "unknown document"),
            page_number=result.document.metadata.get(
                "page_number",
                result.document.metadata.get("page"),
            ),
            passage=result.document.page_content,
            similarity_score=result.score,
        )
        for result in retrieved_chunks
    ]

    return RAGResponse(answer=answer, sources=sources)
