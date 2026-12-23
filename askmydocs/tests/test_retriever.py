"""Tests for connecting question embeddings to FAISS search."""

import unittest
from unittest.mock import patch

import numpy as np
from langchain_core.documents import Document

from app.components.retriever import retrieve_chunks
from app.components.vector_store import SearchResult, create_vector_store


class RetrieverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            Document(
                page_content="Cats often enjoy fish.",
                metadata={"source": "pets.pdf", "page_number": 2},
            ),
            Document(
                page_content="Dogs enjoy going for walks.",
                metadata={"source": "pets.pdf", "page_number": 5},
            ),
            Document(
                page_content="A cake recipe uses flour.",
                metadata={"source": "cookbook.pdf", "page_number": 1},
            ),
        ]
        chunk_embeddings = np.array(
            [
                [1.0, 0.0],
                [0.8, 0.2],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.vector_store = create_vector_store(
            self.chunks,
            chunk_embeddings,
        )
        self.query_embedding = np.array([[1.0, 0.0]], dtype=np.float32)

    def test_retrieves_relevant_chunks_for_a_question(self) -> None:
        with patch(
            "app.components.retriever.embed_chunks",
            return_value=self.query_embedding,
        ):
            results = retrieve_chunks(
                "What do cats like to eat?",
                self.vector_store,
                top_k=2,
            )

        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].document.page_content, "Cats often enjoy fish.")
        self.assertEqual(
            results[1].document.page_content,
            "Dogs enjoy going for walks.",
        )

    def test_uses_the_embedding_module_for_the_question(self) -> None:
        question = "What do cats like to eat?"
        model_name = "a-configurable-model"

        with patch(
            "app.components.retriever.embed_chunks",
            return_value=self.query_embedding,
        ) as embed_mock:
            retrieve_chunks(
                question,
                self.vector_store,
                top_k=1,
                model_name=model_name,
            )

        embed_mock.assert_called_once()
        embedded_documents = embed_mock.call_args.args[0]
        self.assertEqual(len(embedded_documents), 1)
        self.assertIsInstance(embedded_documents[0], Document)
        self.assertEqual(embedded_documents[0].page_content, question)
        self.assertEqual(embed_mock.call_args.kwargs["model_name"], model_name)

    def test_passes_the_query_vector_and_top_k_to_faiss_search(self) -> None:
        expected_results = [
            SearchResult(document=self.chunks[0], score=1.0),
        ]

        with (
            patch(
                "app.components.retriever.embed_chunks",
                return_value=self.query_embedding,
            ),
            patch(
                "app.components.retriever.search_vector_store",
                return_value=expected_results,
            ) as search_mock,
        ):
            results = retrieve_chunks(
                "Question",
                self.vector_store,
                top_k=1,
            )

        self.assertIs(results, expected_results)
        search_mock.assert_called_once()
        self.assertIs(search_mock.call_args.args[0], self.vector_store)
        np.testing.assert_array_equal(
            search_mock.call_args.kwargs["query_embedding"],
            self.query_embedding[0],
        )
        self.assertEqual(search_mock.call_args.kwargs["top_k"], 1)

    def test_keeps_page_and_document_metadata_in_results(self) -> None:
        with patch(
            "app.components.retriever.embed_chunks",
            return_value=self.query_embedding,
        ):
            result = retrieve_chunks(
                "What do cats like to eat?",
                self.vector_store,
                top_k=1,
            )[0]

        self.assertEqual(result.document.metadata["source"], "pets.pdf")
        self.assertEqual(result.document.metadata["page_number"], 2)

    def test_rejects_an_empty_question_without_embedding_it(self) -> None:
        with patch("app.components.retriever.embed_chunks") as embed_mock:
            with self.assertRaises(ValueError):
                retrieve_chunks("  \n ", self.vector_store)

        embed_mock.assert_not_called()

    def test_rejects_a_non_string_question(self) -> None:
        with self.assertRaises(TypeError):
            retrieve_chunks(None, self.vector_store)


if __name__ == "__main__":
    unittest.main()
