"""Tests for reading PDF text, page numbers, and metadata."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from pypdf import PdfWriter
from pypdf.errors import PdfReadError
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.components.pdf_loader import (
    EmptyPDFError,
    InvalidPDFError,
    load_pdf,
    open_pdf_pages,
)


class NamedBytesIO(BytesIO):
    """A small stand-in for an uploaded file with a file name."""

    name = "uploaded-sample.pdf"


def create_sample_pdf(page_texts: list[str | None]) -> bytes:
    """Build a tiny PDF for tests without adding another package dependency."""
    writer = PdfWriter()
    writer.add_metadata({"/Title": "Sample PDF", "/Author": "AskMyDocs test"})

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_reference = writer._add_object(font)

    for text in page_texts:
        page = writer.add_blank_page(width=612, height=792)

        if text is not None:
            page[NameObject("/Resources")] = DictionaryObject(
                {
                    NameObject("/Font"): DictionaryObject(
                        {NameObject("/F1"): font_reference}
                    )
                }
            )

            escaped_text = text.replace("\\", "\\\\")
            escaped_text = escaped_text.replace("(", "\\(").replace(")", "\\)")
            content = DecodedStreamObject()
            content.set_data(
                f"BT /F1 12 Tf 72 720 Td ({escaped_text}) Tj ET".encode("utf-8")
            )
            page[NameObject("/Contents")] = writer._add_object(content)

    sample_pdf = BytesIO()
    writer.write(sample_pdf)
    return sample_pdf.getvalue()


class LoadPDFTests(unittest.TestCase):
    def test_reads_text_pages_and_metadata_from_a_path(self) -> None:
        sample_pdf = create_sample_pdf(
            ["Text on the first page.", None, "Text on the third page."]
        )

        with TemporaryDirectory() as temporary_directory:
            pdf_path = Path(temporary_directory) / "sample.pdf"
            pdf_path.write_bytes(sample_pdf)

            document = load_pdf(pdf_path)

        self.assertEqual(document.name, "sample.pdf")
        self.assertEqual(document.page_count, 3)
        self.assertEqual(
            [page.page_number for page in document.pages],
            [1, 2, 3],
        )
        self.assertIn("Text on the first page.", document.pages[0].text)
        self.assertEqual(document.pages[1].text, "")
        self.assertEqual(document.pages_without_text, [2])
        self.assertEqual(document.metadata["Title"], "Sample PDF")
        self.assertEqual(document.metadata["Author"], "AskMyDocs test")

    def test_reads_uploaded_file_and_restores_its_position(self) -> None:
        uploaded_file = NamedBytesIO(create_sample_pdf(["Uploaded PDF text."]))
        uploaded_file.seek(5)

        document = load_pdf(uploaded_file)

        self.assertEqual(document.name, "uploaded-sample.pdf")
        self.assertIn("Uploaded PDF text.", document.pages[0].text)
        self.assertEqual(uploaded_file.tell(), 5)

    def test_streams_pages_with_filename_and_one_based_page_numbers(self) -> None:
        uploaded_file = NamedBytesIO(
            create_sample_pdf(["Page one.", "Page two."])
        )
        uploaded_file.seek(7)

        with open_pdf_pages(uploaded_file) as pages:
            first = next(pages)
            second = next(pages)

        self.assertEqual(first.name, "uploaded-sample.pdf")
        self.assertEqual(first.page.page_number, 1)
        self.assertEqual(first.metadata["Title"], "Sample PDF")
        self.assertEqual(second.page.page_number, 2)
        self.assertEqual(uploaded_file.tell(), 7)

    def test_rejects_a_valid_pdf_with_no_pages(self) -> None:
        empty_pdf = BytesIO()
        PdfWriter().write(empty_pdf)

        with self.assertRaises(EmptyPDFError):
            load_pdf(BytesIO(empty_pdf.getvalue()))

    def test_rejects_invalid_pdf_data(self) -> None:
        with self.assertRaises(InvalidPDFError):
            load_pdf(BytesIO(b"This is not a PDF file."))

    def test_rejects_encrypted_pdfs(self) -> None:
        writer = PdfWriter()
        writer.add_blank_page(width=612, height=792)
        writer.encrypt("password")
        encrypted_pdf = BytesIO()
        writer.write(encrypted_pdf)

        with self.assertRaisesRegex(InvalidPDFError, "encrypted"):
            load_pdf(BytesIO(encrypted_pdf.getvalue()))

    def test_wraps_page_extraction_errors_and_restores_upload_position(self) -> None:
        page = Mock()
        page.extract_text.side_effect = PdfReadError("broken page")
        reader = Mock(is_encrypted=False, pages=[page], metadata=None)
        uploaded_file = NamedBytesIO(b"unused by mocked reader")
        uploaded_file.seek(4)

        with patch("app.components.pdf_loader.PdfReader", return_value=reader):
            with self.assertRaisesRegex(InvalidPDFError, "page 1"):
                load_pdf(uploaded_file)

        self.assertEqual(uploaded_file.tell(), 4)
        reader.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
