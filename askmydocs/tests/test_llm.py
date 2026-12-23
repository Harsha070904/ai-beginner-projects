"""Tests for Groq prompt construction and answer generation."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APIConnectionError
from langchain_core.documents import Document

from app.components.llm import (
    DEFAULT_GROQ_MODEL,
    GROUNDING_INSTRUCTIONS,
    NO_CONTEXT_ANSWER,
    GroqRequestError,
    MissingGroqAPIKeyError,
    generate_answer,
)
from app.components.vector_store import SearchResult


def make_search_result(
    text: str = "Cats often enjoy fish.",
    source: str = "pets.pdf",
    page_number: int = 2,
) -> SearchResult:
    """Create one retrieved passage for a test."""
    return SearchResult(
        document=Document(
            page_content=text,
            metadata={"source": source, "page_number": page_number},
        ),
        score=0.9,
    )


def make_groq_response(answer: str) -> SimpleNamespace:
    """Build the small part of a Groq response used by the app."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=answer),
            )
        ]
    )


class GenerateAnswerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.environment = patch.dict(
            os.environ,
            {
                "GROQ_API_KEY": "test-key-not-a-real-secret",
                "GROQ_MODEL": "openai/gpt-oss-20b-test",
            },
            clear=True,
        )
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_generates_an_answer_using_the_configured_groq_model(self) -> None:
        expected_answer = "Cats often enjoy fish. [Source 1: pets.pdf, page 2]"

        with (
            patch("app.components.llm.load_dotenv"),
            patch("app.components.llm.Groq") as groq_mock,
        ):
            groq_mock.return_value.chat.completions.create.return_value = (
                make_groq_response(expected_answer)
            )

            answer = generate_answer(
                "What do cats enjoy?",
                [make_search_result()],
            )

        self.assertEqual(answer, expected_answer)
        groq_mock.assert_called_once_with(api_key="test-key-not-a-real-secret")
        request = groq_mock.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "openai/gpt-oss-20b-test")

    def test_includes_retrieved_context_question_and_grounding_rules(self) -> None:
        with (
            patch("app.components.llm.load_dotenv"),
            patch("app.components.llm.Groq") as groq_mock,
        ):
            groq_mock.return_value.chat.completions.create.return_value = (
                make_groq_response("Cats enjoy fish.")
            )

            generate_answer(
                "What do cats enjoy?",
                [make_search_result()],
            )

        messages = groq_mock.return_value.chat.completions.create.call_args.kwargs[
            "messages"
        ]
        system_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        self.assertIn(GROUNDING_INSTRUCTIONS, system_prompt)
        self.assertIn(NO_CONTEXT_ANSWER, system_prompt)
        self.assertIn("[Source 1: pets.pdf, page 2]", user_prompt)
        self.assertIn("Cats often enjoy fish.", user_prompt)
        self.assertIn("What do cats enjoy?", user_prompt)

    def test_uses_the_default_model_when_no_model_is_configured(self) -> None:
        os.environ.pop("GROQ_MODEL")

        with (
            patch("app.components.llm.load_dotenv"),
            patch("app.components.llm.Groq") as groq_mock,
        ):
            groq_mock.return_value.chat.completions.create.return_value = (
                make_groq_response("A grounded answer.")
            )
            generate_answer("A question?", [make_search_result()])

        request = groq_mock.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], DEFAULT_GROQ_MODEL)

    def test_rejects_a_missing_api_key_without_creating_a_client(self) -> None:
        os.environ.pop("GROQ_API_KEY")

        with (
            patch("app.components.llm.load_dotenv"),
            patch("app.components.llm.Groq") as groq_mock,
        ):
            with self.assertRaises(MissingGroqAPIKeyError):
                generate_answer("A question?", [make_search_result()])

        groq_mock.assert_not_called()

    def test_rejects_an_empty_question(self) -> None:
        with patch("app.components.llm.Groq") as groq_mock:
            with self.assertRaises(ValueError):
                generate_answer("  ", [make_search_result()])

        groq_mock.assert_not_called()

    def test_returns_a_clear_answer_without_calling_groq_for_empty_context(self) -> None:
        with patch("app.components.llm.Groq") as groq_mock:
            answer = generate_answer("A question?", [])

        self.assertEqual(answer, NO_CONTEXT_ANSWER)
        groq_mock.assert_not_called()

    def test_reports_groq_api_errors_without_exposing_credentials(self) -> None:
        request = httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        )

        with (
            patch("app.components.llm.load_dotenv"),
            patch("app.components.llm.Groq") as groq_mock,
        ):
            groq_mock.return_value.chat.completions.create.side_effect = (
                APIConnectionError(request=request)
            )

            with self.assertRaises(GroqRequestError) as error:
                generate_answer("A question?", [make_search_result()])

        self.assertNotIn("test-key-not-a-real-secret", str(error.exception))


if __name__ == "__main__":
    unittest.main()
