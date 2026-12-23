"""Tests for FAISS vector storage and similarity search."""

import unittest

import numpy as np
from langchain_core.documents import Document

from app.components.vector_store import (
    FAISSVectorStore,
    add_embeddings,
    create_empty_vector_store,
    create_vector_store,
    search_vector_store,
)


class VectorStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.chunks = [
            Document(
                page_content="Information about cats.",
                metadata={"source": "pets.pdf", "page_number": 1},
            ),
            Document(
                page_content="Information about dogs.",
                metadata={"source": "pets.pdf", "page_number": 2},
            ),
            Document(
                page_content="Information about cooking.",
                metadata={"source": "cookbook.pdf", "page_number": 3},
            ),
        ]
        self.embeddings = np.array(
            [
                [1.0, 0.0],
                [0.8, 0.2],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        self.vector_store = create_vector_store(self.chunks, self.embeddings)

    def test_creates_a_faiss_index_for_all_chunks(self) -> None:
        self.assertIsInstance(self.vector_store, FAISSVectorStore)
        self.assertEqual(self.vector_store.index.ntotal, 3)
        self.assertEqual(self.vector_store.embedding_dimension, 2)

    def test_search_returns_the_most_similar_chunks_first(self) -> None:
        results = search_vector_store(
            self.vector_store,
            query_embedding=[1.0, 0.0],
            top_k=2,
        )

        self.assertEqual(
            [result.document.page_content for result in results],
            ["Information about cats.", "Information about dogs."],
        )
        self.assertGreaterEqual(results[0].score, results[1].score)

    def test_returns_no_more_than_the_requested_top_k(self) -> None:
        results = search_vector_store(
            self.vector_store,
            query_embedding=np.array([[1.0, 0.0]], dtype=np.float32),
            top_k=1,
        )

        self.assertEqual(len(results), 1)

    def test_search_results_keep_chunk_metadata(self) -> None:
        result = search_vector_store(
            self.vector_store,
            query_embedding=[1.0, 0.0],
            top_k=1,
        )[0]

        self.assertEqual(result.document.metadata["source"], "pets.pdf")
        self.assertEqual(result.document.metadata["page_number"], 1)
        self.assertEqual(result.document.page_content, "Information about cats.")

    def test_rejects_empty_chunks(self) -> None:
        with self.assertRaises(ValueError):
            create_vector_store([], np.empty((0, 2), dtype=np.float32))

    def test_rejects_invalid_embedding_dimensions(self) -> None:
        with self.assertRaises(ValueError):
            create_vector_store(self.chunks, np.array([1.0, 0.0]))
        with self.assertRaises(ValueError):
            create_vector_store(self.chunks, np.ones((2, 2), dtype=np.float32))
        with self.assertRaises(ValueError):
            create_vector_store(self.chunks, np.empty((3, 0), dtype=np.float32))
        with self.assertRaises(ValueError):
            search_vector_store(self.vector_store, [1.0, 0.0, 0.0])

    def test_rejects_invalid_search_settings(self) -> None:
        with self.assertRaises(ValueError):
            search_vector_store(self.vector_store, [1.0, 0.0], top_k=0)
        with self.assertRaises(ValueError):
            search_vector_store(self.vector_store, [0.0, 0.0])

    def test_adds_embedding_batches_without_losing_document_alignment(self) -> None:
        vector_store = create_empty_vector_store(2)
        add_embeddings(vector_store, self.chunks[:2], self.embeddings[:2])
        add_embeddings(vector_store, self.chunks[2:], self.embeddings[2:])

        self.assertEqual(vector_store.index.ntotal, 3)
        self.assertEqual(
            [document.page_content for document in vector_store.documents],
            [document.page_content for document in self.chunks],
        )
        result = search_vector_store(vector_store, [0.0, 1.0], top_k=1)[0]
        self.assertEqual(result.document.metadata["source"], "cookbook.pdf")
        self.assertEqual(result.document.metadata["page_number"], 3)

    def test_rejects_incremental_batches_with_mismatched_dimensions(self) -> None:
        vector_store = create_empty_vector_store(2)
        with self.assertRaises(ValueError):
            add_embeddings(vector_store, self.chunks[:1], [[1.0, 0.0, 1.0]])
        self.assertEqual(vector_store.index.ntotal, 0)
        self.assertEqual(vector_store.documents, [])

    def test_search_on_a_valid_empty_index_returns_no_results(self) -> None:
        vector_store = create_empty_vector_store(2)

        self.assertEqual(search_vector_store(vector_store, [1.0, 0.0]), [])


if __name__ == "__main__":
    unittest.main()
