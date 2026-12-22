
import pytest

from chatbot import (
    find_matching_answer,
    load_faq_data,
    clean_question,
    get_fallback_response,
    FALLBACK_RESPONSE
)


# Sample FAQ data for testing
sample_faqs = [
    {
        "question": "How long does shipping take?",
        "keywords": ["shipping", "delivery", "days"],
        "answer": "Shipping takes 3-5 business days."
    },
    {
        "question": "How can I track my order?",
        "keywords": ["track", "order", "tracking"],
        "answer": "Use the tracking link sent to your email."
    },
    {
        "question": "Can I return a product?",
        "keywords": ["return", "refund", "product"],
        "answer": "You can return products within 30 days."
    }
]


def test_shipping_question():
    answer = find_matching_answer("How long does shipping take?", sample_faqs)
    assert "3-5 business days" in answer


def test_order_tracking():
    answer = find_matching_answer("How can I track my order?", sample_faqs)
    assert "tracking link" in answer


def test_return_policy():
    answer = find_matching_answer("Can I return a product?", sample_faqs)
    assert "30 days" in answer


def test_unknown_question():
    answer = find_matching_answer("What is the weather?", sample_faqs)
    assert answer == FALLBACK_RESPONSE


def test_empty_question():
    answer = find_matching_answer("   ", sample_faqs)
    assert answer == "Please type a question so I can try to help."


def test_clean_question():
    answer = clean_question("  HELLO!!! ")
    assert answer == "hello"


def test_fallback_response():
    assert get_fallback_response() == FALLBACK_RESPONSE


def test_actual_faq_data_contains_entries():
    faqs = load_faq_data()

    assert len(faqs) > 0

    for entry in faqs:
        assert "question" in entry
        assert "keywords" in entry
        assert "answer" in entry
