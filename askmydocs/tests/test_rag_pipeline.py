"""Tests for end-to-end RAG pipeline orchestration without live API calls."""

import unittest
from unittest.mock import call, patch

import numpy as np
from langchain_core.documents import Document

from app.components.llm import GroqRequestError
from app.components.pdf_loader import (
    InvalidPDFError,
    PDFDocument,
    PDFPage,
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

        with (
            patch(
                "app.components.rag_pipeline.load_pdf",
                return_value=self.pdf_document,
            ),
            patch(
                "app.components.rag_pipeline.split_document",
                return_value=[self.chunk],
            ) as split_mock,
            patch(
                "app.components.rag_pipeline.embed_chunks",
                return_value=embeddings,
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
        split_mock.assert_called_once_with(
            self.pdf_document,
            chunk_size=500,
            chunk_overlap=50,
        )
        embed_mock.assert_called_once_with(
            [self.chunk],
            model_name="test-model",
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

        with (
            patch(
                "app.components.rag_pipeline.load_pdf",
                side_effect=[first_pdf, second_pdf],
            ) as load_mock,
            patch(
                "app.components.rag_pipeline.split_document",
                side_effect=[[first_chunk], [second_chunk]],
            ),
            patch(
                "app.components.rag_pipeline.embed_chunks",
                return_value=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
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
        embedded_chunks = embed_mock.call_args.args[0]
        self.assertEqual(
            [chunk.metadata["source"] for chunk in embedded_chunks],
            ["first.pdf", "second.pdf"],
        )

    def test_raises_a_clear_error_when_a_pdf_has_no_text_chunks(self) -> None:
        blank_pdf = PDFDocument(
            name="scanned.pdf",
            metadata={},
            pages=[PDFPage(page_number=1, text="")],
        )

        with (
            patch("app.components.rag_pipeline.load_pdf", return_value=blank_pdf),
            patch("app.components.rag_pipeline.split_document", return_value=[]),
            patch("app.components.rag_pipeline.embed_chunks") as embed_mock,
        ):
            with self.assertRaisesRegex(EmptyDocumentError, "scanned.pdf"):
                process_pdfs("scanned.pdf")

        embed_mock.assert_not_called()

    def test_propagates_invalid_pdf_errors(self) -> None:
        with patch(
            "app.components.rag_pipeline.load_pdf",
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
