"""Tests for end-to-end RAG pipeline orchestration without live API calls."""

import unittest
from contextlib import contextmanager
from io import BytesIO
from unittest.mock import call, patch

import numpy as np
from langchain_core.documents import Document
from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)

from app.components.llm import GroqRequestError
from app.components.pdf_loader import (
    InvalidPDFError,
    PDFDocument,
    PDFPage,
    PDFPageRecord,
)
from app.components.rag_pipeline import (
    EmptyDocumentError,
    ProcessedDocuments,
    RAGResponse,
    ask_question,
    process_pdfs,
)
from app.components.vector_store import (
    SearchResult,
    create_vector_store,
)


@contextmanager
def page_stream(pdf_document: PDFDocument):
    """Provide one PDF's pages through the streaming loader interface."""
    yield iter(
        PDFPageRecord(pdf_document.name, pdf_document.metadata, page)
        for page in pdf_document.pages
    )


def create_text_pdf(page_texts: list[str]) -> bytes:
    """Create a small text PDF for the complete pipeline integration test."""
    writer = PdfWriter()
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
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): font_reference}
                )
            }
        )
        content = DecodedStreamObject()
        content.set_data(
            f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode("utf-8")
        )
        page[NameObject("/Contents")] = writer._add_object(content)

    pdf_bytes = BytesIO()
    writer.write(pdf_bytes)
    return pdf_bytes.getvalue()


class NamedPDF(BytesIO):
    """A seekable uploaded-file stand-in that preserves its original name."""

    name = "integration.pdf"


class RAGPipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pdf_document = PDFDocument(
            name="guide.pdf",
            metadata={"Title": "A Simple Guide"},
            pages=[PDFPage(page_number=3, text="Helpful text from the guide.")],
        )
        self.chunk = Document(
            page_content="Helpful text from the guide.",
            metadata={
                "Title": "A Simple Guide",
                "source": "guide.pdf",
                "page_number": 3,
            },
        )
        self.vector_store = create_vector_store(
            [self.chunk],
            np.array([[1.0, 0.0]], dtype=np.float32),
        )
        self.processed_documents = ProcessedDocuments(
            vector_store=self.vector_store,
            document_names=("guide.pdf",),
            chunk_count=1,
        )
        self.search_result = SearchResult(document=self.chunk, score=0.95)

    def test_processes_one_pdf_into_a_reusable_index(self) -> None:
        embeddings = np.array([[1.0, 0.0]], dtype=np.float32)

        def fake_embedding_batches(chunks, model_name, batch_size):
            self.assertEqual(list(chunks), [self.chunk])
            yield [self.chunk], embeddings

        with (
            patch(
                "app.components.rag_pipeline.open_pdf_pages",
                return_value=page_stream(self.pdf_document),
            ) as open_mock,
            patch(
                "app.components.rag_pipeline.iter_page_chunks",
                return_value=iter([self.chunk]),
            ) as split_mock,
            patch(
                "app.components.rag_pipeline.iter_embedding_batches",
                side_effect=fake_embedding_batches,
            ) as embed_mock,
        ):
            processed = process_pdfs(
                "guide.pdf",
                chunk_size=500,
                chunk_overlap=50,
                embedding_model_name="test-model",
            )

        self.assertEqual(processed.document_names, ("guide.pdf",))
        self.assertEqual(processed.chunk_count, 1)
        self.assertEqual(processed.vector_store.index.ntotal, 1)
        open_mock.assert_called_once_with("guide.pdf")
        split_mock.assert_called_once_with(
            self.pdf_document.pages[0],
            document_name="guide.pdf",
            document_metadata=self.pdf_document.metadata,
            chunk_size=500,
            chunk_overlap=50,
        )
        embed_mock.assert_called_once_with(
            unittest.mock.ANY,
            model_name="test-model",
            batch_size=8,
        )

    def test_processes_multiple_pdfs_and_keeps_each_source(self) -> None:
        first_pdf = PDFDocument(
            name="first.pdf",
            metadata={},
            pages=[PDFPage(page_number=1, text="First source text.")],
        )
        second_pdf = PDFDocument(
            name="second.pdf",
            metadata={},
            pages=[PDFPage(page_number=1, text="Second source text.")],
        )
        first_chunk = Document(
            page_content="First source text.",
            metadata={"source": "first.pdf", "page_number": 1},
        )
        second_chunk = Document(
            page_content="Second source text.",
            metadata={"source": "second.pdf", "page_number": 1},
        )

        embedded_chunk_batches = []

        def fake_embedding_batches(chunks, model_name, batch_size):
            chunk_batch = list(chunks)
            embedded_chunk_batches.append(chunk_batch)
            yield chunk_batch, np.array(
                [[1.0, 0.0], [0.0, 1.0]],
                dtype=np.float32,
            )

        with (
            patch(
                "app.components.rag_pipeline.open_pdf_pages",
                side_effect=[page_stream(first_pdf), page_stream(second_pdf)],
            ) as load_mock,
            patch(
                "app.components.rag_pipeline.iter_page_chunks",
                side_effect=[[first_chunk], [second_chunk]],
            ),
            patch(
                "app.components.rag_pipeline.iter_embedding_batches",
                side_effect=fake_embedding_batches,
            ) as embed_mock,
        ):
            processed = process_pdfs(["first.pdf", "second.pdf"])

        self.assertEqual(
            processed.document_names,
            ("first.pdf", "second.pdf"),
        )
        self.assertEqual(processed.chunk_count, 2)
        load_mock.assert_has_calls(
            [
                call("first.pdf"),
                call("second.pdf"),
            ]
        )
        self.assertEqual(
            [
                chunk.metadata["source"]
                for batch in embedded_chunk_batches
                for chunk in batch
            ],
            ["first.pdf", "second.pdf"],
        )

    def test_end_to_end_processing_keeps_page_citations(self) -> None:
        uploaded_pdf = NamedPDF(
            create_text_pdf(
                [
                    "First page text about apples.",
                    "Second page text about trains.",
                ]
            )
        )

        class FakeEmbeddingModel:
            def embed(self, texts, batch_size):
                return iter(
                    [
                        np.array(
                            [1.0, 0.0]
                            if "first" in text.lower()
                            else [0.0, 1.0],
                            dtype=np.float32,
                        )
                        for text in texts
                    ]
                )

        with (
            patch(
                "app.components.embeddings._load_model",
                return_value=FakeEmbeddingModel(),
            ),
            patch(
                "app.components.rag_pipeline.generate_answer",
                return_value="The first page discusses apples.",
            ),
        ):
            processed = process_pdfs(uploaded_pdf)
            response = ask_question("What is on the first page?", processed)

        self.assertEqual(processed.document_names, ("integration.pdf",))
        self.assertEqual(processed.chunk_count, 2)
        self.assertEqual(response.answer, "The first page discusses apples.")
        self.assertGreaterEqual(len(response.sources), 1)

        first_page_source = next(
            (
                source
                for source in response.sources
                if source.source == "integration.pdf"
                and source.page_number == 1
                and "apples" in source.passage
            ),
            None,
        )

        self.assertIsNotNone(first_page_source)

    def test_raises_a_clear_error_when_a_pdf_has_no_text_chunks(self) -> None:
        blank_pdf = PDFDocument(
            name="scanned.pdf",
            metadata={},
            pages=[PDFPage(page_number=1, text="")],
        )

        with (
            patch(
                "app.components.rag_pipeline.open_pdf_pages",
                return_value=page_stream(blank_pdf),
            ),
            patch("app.components.embeddings._load_model") as load_model,
        ):
            with self.assertRaisesRegex(EmptyDocumentError, "scanned.pdf"):
                process_pdfs("scanned.pdf")

        load_model.assert_not_called()

    def test_propagates_invalid_pdf_errors(self) -> None:
        with patch(
            "app.components.rag_pipeline.open_pdf_pages",
            side_effect=InvalidPDFError("not a valid PDF"),
        ):
            with self.assertRaises(InvalidPDFError):
                process_pdfs("broken.pdf")

    def test_rejects_empty_or_invalid_pdf_inputs(self) -> None:
        with self.assertRaises(ValueError):
            process_pdfs([])
        with self.assertRaises(TypeError):
            process_pdfs([None])
        with self.assertRaises(TypeError):
            process_pdfs(None)

    def test_asks_a_question_and_returns_answer_with_page_sources(self) -> None:
        with (
            patch(
                "app.components.rag_pipeline.retrieve_chunks",
                return_value=[self.search_result],
            ) as retrieve_mock,
            patch(
                "app.components.rag_pipeline.generate_answer",
                return_value="The guide contains helpful text. [Source 1: guide.pdf, page 3]",
            ) as answer_mock,
        ):
            response = ask_question(
                "What does the guide contain?",
                self.processed_documents,
                top_k=2,
            )

        self.assertIsInstance(response, RAGResponse)
        self.assertIn("helpful text", response.answer)
        self.assertEqual(len(response.sources), 1)
        self.assertEqual(response.sources[0].source, "guide.pdf")
        self.assertEqual(response.sources[0].page_number, 3)
        self.assertEqual(response.sources[0].passage, self.chunk.page_content)
        retrieve_mock.assert_called_once_with(
            "What does the guide contain?",
            self.vector_store,
            top_k=2,
        )
        answer_mock.assert_called_once_with(
            "What does the guide contain?",
            [self.search_result],
        )

    def test_propagates_groq_errors_without_reprocessing_documents(self) -> None:
        with (
            patch(
                "app.components.rag_pipeline.retrieve_chunks",
                return_value=[self.search_result],
            ),
            patch(
                "app.components.rag_pipeline.generate_answer",
                side_effect=GroqRequestError("Groq request failed."),
            ),
            patch("app.components.rag_pipeline.process_pdfs") as process_mock,
        ):
            with self.assertRaises(GroqRequestError):
                ask_question("A question?", self.processed_documents)

        process_mock.assert_not_called()

    def test_rejects_empty_questions_and_invalid_processed_objects(self) -> None:
        with self.assertRaises(ValueError):
            ask_question("", self.processed_documents)
        with self.assertRaises(TypeError):
            ask_question("A question?", object())


if __name__ == "__main__":
    unittest.main()
