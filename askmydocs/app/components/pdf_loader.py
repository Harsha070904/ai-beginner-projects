"""Read PDF files and keep extracted text grouped by its original page."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, TypeAlias

from pypdf import PdfReader
from pypdf.errors import PdfReadError


PDFSource: TypeAlias = str | os.PathLike[str] | BinaryIO


class PDFLoaderError(Exception):
    """Base error for problems that happen while loading a PDF."""


class InvalidPDFError(PDFLoaderError):
    """Raised when a source cannot be read as a usable PDF."""


class EmptyPDFError(PDFLoaderError):
    """Raised when a valid PDF contains no pages."""


@dataclass(frozen=True)
class PDFPage:
    """Text and its one-based page number from a PDF."""

    page_number: int
    text: str

    @property
    def has_text(self) -> bool:
        """Return whether this page contains extractable, non-whitespace text."""
        return bool(self.text.strip())


@dataclass(frozen=True)
class PDFDocument:
    """The extracted pages and basic information about the source PDF."""

    name: str
    metadata: dict[str, str]
    pages: list[PDFPage]

    @property
    def page_count(self) -> int:
        """Return the number of pages in the PDF."""
        return len(self.pages)

    @property
    def pages_without_text(self) -> list[int]:
        """Return page numbers where PyPDF could not find text."""
        return [page.page_number for page in self.pages if not page.has_text]


def load_pdf(source: PDFSource) -> PDFDocument:
    """Extract text from a PDF path or uploaded, seekable binary file.

    Pages with no extractable text are kept with an empty string, so their
    original page numbers are not lost.
    """
    is_path = isinstance(source, (str, os.PathLike))
    original_position: int | None = None

    if is_path:
        file_name = Path(source).name
        reader_source = os.fspath(source)
    else:
        file_name = Path(str(getattr(source, "name", "uploaded.pdf"))).name
        reader_source = source

        try:
            original_position = source.tell()
            source.seek(0)
        except (AttributeError, OSError, ValueError) as error:
            raise InvalidPDFError(
                "The uploaded PDF must be a seekable binary file."
            ) from error

    try:
        reader = PdfReader(reader_source, strict=False)

        if reader.is_encrypted:
            raise InvalidPDFError(
                f"'{file_name}' is encrypted. Please provide an unlocked PDF."
            )

        if len(reader.pages) == 0:
            raise EmptyPDFError(f"'{file_name}' contains no pages.")

        pdf_metadata: dict[str, str] = {}
        if reader.metadata is not None:
            pdf_metadata = {
                str(key).lstrip("/"): str(value)
                for key, value in reader.metadata.items()
                if value is not None
            }

        pages: list[PDFPage] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
            except PdfReadError as error:
                raise InvalidPDFError(
                    f"Could not extract text from page {page_number} "
                    f"of '{file_name}': {error}"
                ) from error

            pages.append(PDFPage(page_number=page_number, text=page_text))

        return PDFDocument(
            name=file_name,
            metadata=pdf_metadata,
            pages=pages,
        )
    except (PdfReadError, OSError, ValueError, TypeError) as error:
        raise InvalidPDFError(
            f"Could not read '{file_name}' as a valid PDF: {error}"
        ) from error
    finally:
        if original_position is not None:
            try:
                source.seek(original_position)
            except (OSError, ValueError) as error:
                raise InvalidPDFError(
                    f"Could not restore the uploaded file position: {error}"
                ) from error
