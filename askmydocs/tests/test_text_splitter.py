"""Tests for splitting PDF pages into metadata-aware text chunks."""

import unittest

from app.components.pdf_loader import PDFDocument, PDFPage
from app.components.text_splitter import iter_page_chunks, split_document


class SplitDocumentTests(unittest.TestCase):
    def test_splits_long_page_text_into_smaller_chunks(self) -> None:
        document = PDFDocument(
            name="sample.pdf",
            metadata={},
            pages=[PDFPage(page_number=1, text="The quick brown fox jumps over the lazy dog.")],
        )

        chunks = split_document(document, chunk_size=15, chunk_overlap=0)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 15 for chunk in chunks))
        combined_text = " ".join(chunk.page_content for chunk in chunks)
        self.assertIn("The quick brown", combined_text)
        self.assertIn("lazy dog.", combined_text)

    def test_keeps_chunks_separate_and_labeled_across_pages(self) -> None:
        document = PDFDocument(
            name="two-pages.pdf",
            metadata={},
            pages=[
                PDFPage(page_number=1, text="First page content."),
                PDFPage(page_number=2, text="Second page content."),
            ],
        )

        chunks = split_document(document, chunk_size=12, chunk_overlap=0)

        self.assertEqual(
            {chunk.metadata["page_number"] for chunk in chunks},
            {1, 2},
        )
        for chunk in chunks:
            if "First" in chunk.page_content:
                self.assertEqual(chunk.metadata["page_number"], 1)
            if "Second" in chunk.page_content:
                self.assertEqual(chunk.metadata["page_number"], 2)

    def test_copies_document_metadata_to_every_chunk(self) -> None:
        document = PDFDocument(
            name="guide.pdf",
            metadata={"Title": "A Simple Guide", "Author": "Sam"},
            pages=[PDFPage(page_number=4, text="A sentence long enough to make chunks.")],
        )

        chunks = split_document(document, chunk_size=12, chunk_overlap=0)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertEqual(chunk.metadata["Title"], "A Simple Guide")
            self.assertEqual(chunk.metadata["Author"], "Sam")
            self.assertEqual(chunk.metadata["source"], "guide.pdf")
            self.assertEqual(chunk.metadata["page_number"], 4)

    def test_returns_no_chunks_for_empty_document_text(self) -> None:
        empty_document = PDFDocument(name="empty.pdf", metadata={}, pages=[])
        blank_pages_document = PDFDocument(
            name="blank.pdf",
            metadata={},
            pages=[
                PDFPage(page_number=1, text=""),
                PDFPage(page_number=2, text="   \n "),
            ],
        )

        self.assertEqual(split_document(empty_document), [])
        self.assertEqual(split_document(blank_pages_document), [])

    def test_neighboring_chunks_share_the_configured_overlap(self) -> None:
        document = PDFDocument(
            name="alphabet.pdf",
            metadata={},
            pages=[PDFPage(page_number=1, text="abcdefghijklmnopqrstuvwxyz")],
        )

        chunks = split_document(document, chunk_size=10, chunk_overlap=3)
        chunk_texts = [chunk.page_content for chunk in chunks]

        self.assertEqual(
            chunk_texts,
            ["abcdefghij", "hijklmnopq", "opqrstuvwx", "vwxyz"],
        )
        for previous_chunk, next_chunk in zip(chunk_texts, chunk_texts[1:]):
            self.assertEqual(previous_chunk[-3:], next_chunk[:3])

    def test_rejects_invalid_chunk_settings(self) -> None:
        document = PDFDocument(name="sample.pdf", metadata={}, pages=[])

        with self.assertRaises(ValueError):
            split_document(document, chunk_size=0)
        with self.assertRaises(ValueError):
            split_document(document, chunk_overlap=-1)
        with self.assertRaises(ValueError):
            split_document(document, chunk_size=10, chunk_overlap=10)
        with self.assertRaises(TypeError):
            split_document(document, chunk_size=True)

    def test_yields_page_chunks_incrementally_with_source_metadata(self) -> None:
        page = PDFPage(page_number=8, text="0123456789abcdefghij")
        chunks = iter_page_chunks(
            page,
            document_name="large.pdf",
            document_metadata={"Title": "Large PDF"},
            chunk_size=8,
            chunk_overlap=2,
        )

        first_chunk = next(chunks)
        self.assertEqual(first_chunk.metadata["source"], "large.pdf")
        self.assertEqual(first_chunk.metadata["page_number"], 8)
        self.assertEqual(first_chunk.metadata["Title"], "Large PDF")
        self.assertTrue(next(chunks).page_content)


if __name__ == "__main__":
    unittest.main()
