"""Split extracted PDF text into smaller, page-aware LangChain documents."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.components.pdf_loader import PDFDocument


def split_document(
    document: PDFDocument,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Split every non-empty PDF page into chunks with source metadata.

    Each returned LangChain Document represents one chunk. Chunks never cross
    page boundaries, so each keeps the page number it came from.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks: list[Document] = []

    for page in document.pages:
        if not page.text.strip():
            continue

        page_metadata = {
            **document.metadata,
            "source": document.name,
            "page_number": page.page_number,
        }
        page_document = Document(
            page_content=page.text,
            metadata=page_metadata,
        )
        chunks.extend(splitter.split_documents([page_document]))

    return chunks
