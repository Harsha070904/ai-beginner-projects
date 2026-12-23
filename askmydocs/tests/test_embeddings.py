"""Tests for converting LangChain text chunks into sentence embeddings."""

import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
from langchain_core.documents import Document

from app.components.embeddings import embed_chunks, iter_embedding_batches


class EmbedChunksTests(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("ASKMYDOCS_RUN_MODEL_TESTS") == "1",
        "set ASKMYDOCS_RUN_MODEL_TESTS=1 to load the ONNX model",
    )
    def test_generates_an_embedding_for_normal_text(self) -> None:
        chunks = [Document(page_content="A cat is sleeping on a sofa.")]

        embeddings = embed_chunks(chunks)

        self.assertEqual(embeddings.shape, (1, 384))
        self.assertTrue(np.all(np.isfinite(embeddings)))

    @unittest.skipUnless(
        os.environ.get("ASKMYDOCS_RUN_MODEL_TESTS") == "1",
        "set ASKMYDOCS_RUN_MODEL_TESTS=1 to load the ONNX model",
    )
    def test_generates_one_embedding_for_each_chunk(self) -> None:
        chunks = [
            Document(page_content="A cat is sleeping."),
            Document(page_content="A dog is running."),
            Document(page_content="A bird is flying."),
        ]

        embeddings = embed_chunks(chunks)

        self.assertEqual(embeddings.shape, (3, 384))

    @unittest.skipUnless(
        os.environ.get("ASKMYDOCS_RUN_MODEL_TESTS") == "1",
        "set ASKMYDOCS_RUN_MODEL_TESTS=1 to load the ONNX model",
    )
    def test_returns_a_two_dimensional_vector_array(self) -> None:
        embeddings = embed_chunks(
            [Document(page_content="The library closes at five.")]
        )

        self.assertIsInstance(embeddings, np.ndarray)
        self.assertEqual(embeddings.ndim, 2)
        self.assertEqual(embeddings.shape[1], 384)
        self.assertAlmostEqual(float(np.linalg.norm(embeddings[0])), 1.0, places=5)

    @unittest.skipUnless(
        os.environ.get("ASKMYDOCS_RUN_MODEL_TESTS") == "1",
        "set ASKMYDOCS_RUN_MODEL_TESTS=1 to load the ONNX model",
    )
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

    def test_generates_small_contiguous_normalized_batches(self) -> None:
        chunks = [
            Document(page_content=f"Sentence {index}.")
            for index in range(5)
        ]
        model = Mock()
        model.embed.side_effect = lambda texts, batch_size: iter(
            [np.array([3.0, 4.0], dtype=np.float32) for _ in texts]
        )

        with patch("app.components.embeddings._load_model", return_value=model):
            batches = list(
                iter_embedding_batches(chunks, batch_size=2, model_name="test")
            )

        self.assertEqual([len(documents) for documents, _ in batches], [2, 2, 1])
        for _, vectors in batches:
            self.assertEqual(vectors.dtype, np.float32)
            self.assertTrue(vectors.flags.c_contiguous)
            np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0)
        self.assertEqual(model.embed.call_count, 3)

    def test_rejects_invalid_batch_settings_and_embedding_output(self) -> None:
        with self.assertRaises(ValueError):
            list(iter_embedding_batches([], batch_size=0))

        model = Mock()
        model.embed.return_value = iter([np.array([1.0, np.nan])])
        with patch("app.components.embeddings._load_model", return_value=model):
            with self.assertRaisesRegex(ValueError, "finite"):
                list(
                    iter_embedding_batches(
                        [Document(page_content="A sentence.")],
                        model_name="test",
                    )
                )

    def test_empty_batch_input_does_not_load_the_model(self) -> None:
        with patch("app.components.embeddings._load_model") as load_model:
            batches = list(iter_embedding_batches([]))

        self.assertEqual(batches, [])
        load_model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
