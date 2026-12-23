"""Split extracted PDF text into smaller, page-aware LangChain documents."""

from collections.abc import Iterator, Mapping

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.components.pdf_loader import PDFDocument, PDFPage


def _validate_chunk_settings(chunk_size: int, chunk_overlap: int) -> None:
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer.")
    if isinstance(chunk_overlap, bool) or not isinstance(chunk_overlap, int):
        raise TypeError("chunk_overlap must be an integer.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")


def iter_page_chunks(
    page: PDFPage,
    document_name: str,
    document_metadata: Mapping[str, str],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> Iterator[Document]:
    """Yield chunks from one page with its source filename and page number."""
    _validate_chunk_settings(chunk_size, chunk_overlap)
    if not isinstance(page, PDFPage):
        raise TypeError("page must be a PDFPage.")
    if not isinstance(document_name, str) or not document_name:
        raise ValueError("document_name cannot be empty.")
    if not isinstance(document_metadata, Mapping):
        raise TypeError("document_metadata must be a mapping.")

    if not page.text.strip():
        return

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    metadata = {
        **document_metadata,
        "source": document_name,
        "page_number": page.page_number,
    }

    for text_chunk in splitter.split_text(page.text):
        yield Document(page_content=text_chunk, metadata=metadata.copy())


def split_document(
    document: PDFDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split every non-empty PDF page into chunks with source metadata.

    Each returned LangChain Document represents one chunk. Chunks never cross
    page boundaries, so each keeps the page number it came from.
    """
    _validate_chunk_settings(chunk_size, chunk_overlap)
    if not isinstance(document, PDFDocument):
        raise TypeError("document must be a PDFDocument.")

    chunks: list[Document] = []
    for page in document.pages:
        chunks.extend(
            iter_page_chunks(
                page,
                document_name=document.name,
                document_metadata=document.metadata,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return chunks
