"""Tests for converting LangChain text chunks into sentence embeddings."""

import unittest

import numpy as np
from langchain_core.documents import Document

from app.components.embeddings import embed_chunks


class EmbedChunksTests(unittest.TestCase):
    def test_generates_an_embedding_for_normal_text(self) -> None:
        chunks = [Document(page_content="A cat is sleeping on a sofa.")]

        embeddings = embed_chunks(chunks)

        self.assertEqual(embeddings.shape, (1, 384))
        self.assertTrue(np.all(np.isfinite(embeddings)))

    def test_generates_one_embedding_for_each_chunk(self) -> None:
        chunks = [
            Document(page_content="A cat is sleeping."),
            Document(page_content="A dog is running."),
            Document(page_content="A bird is flying."),
        ]

        embeddings = embed_chunks(chunks)

        self.assertEqual(embeddings.shape, (3, 384))

    def test_returns_a_two_dimensional_vector_array(self) -> None:
        embeddings = embed_chunks(
            [Document(page_content="The library closes at five.")]
        )

        self.assertIsInstance(embeddings, np.ndarray)
        self.assertEqual(embeddings.ndim, 2)
        self.assertEqual(embeddings.shape[1], 384)
        self.assertAlmostEqual(float(np.linalg.norm(embeddings[0])), 1.0, places=5)

    def test_related_sentences_are_closer_than_unrelated_sentences(self) -> None:
        chunks = [
            Document(page_content="A puppy is playing outside."),
            Document(page_content="A dog is running in the park."),
            Document(page_content="The stock market closed higher today."),
        ]

        embeddings = embed_chunks(chunks)
        related_similarity = float(np.dot(embeddings[0], embeddings[1]))
        unrelated_similarity = float(np.dot(embeddings[0], embeddings[2]))

        self.assertGreater(related_similarity, unrelated_similarity)

    def test_returns_an_empty_array_for_no_chunks(self) -> None:
        embeddings = embed_chunks([])

        self.assertEqual(embeddings.shape, (0, 0))
        self.assertEqual(embeddings.dtype, np.float32)

    def test_rejects_invalid_chunks(self) -> None:
        with self.assertRaises(TypeError):
            embed_chunks(None)
        with self.assertRaises(TypeError):
            embed_chunks(["This is not a LangChain Document"])
        with self.assertRaises(ValueError):
            embed_chunks([Document(page_content="   ")])

    def test_rejects_an_empty_model_name(self) -> None:
        with self.assertRaises(ValueError):
            embed_chunks(
                [Document(page_content="A sample sentence.")],
                model_name=" ",
            )


if __name__ == "__main__":
    unittest.main()
