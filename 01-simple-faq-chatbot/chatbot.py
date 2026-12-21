import json
from pathlib import Path


FAQ_FILE = Path(__file__).with_name("faq_data.json")
FALLBACK_RESPONSE = (
    "Sorry, I don't know the answer to that yet. "
    "Please try asking about orders, shipping, payments, or returns."
)


def load_faq_data(file_path=FAQ_FILE):
    """Read the FAQ list from a JSON file."""
    try:
        with open(file_path, "r", encoding="utf-8") as file:
            faq_data = json.load(file)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"FAQ file not found: {file_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"FAQ file contains invalid JSON: {file_path}") from error

    if not isinstance(faq_data, list):
        raise ValueError("FAQ data must be a list of FAQ entries.")

    for entry in faq_data:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("question"), str)
            or not isinstance(entry.get("keywords"), list)
            or not all(isinstance(word, str) for word in entry["keywords"])
            or not isinstance(entry.get("answer"), str)
        ):
            raise ValueError(
                "Each FAQ entry must have a question, a list of keywords, and an answer."
            )

    return faq_data


def clean_question(question):
    """Make a question lowercase, remove common punctuation, and tidy spaces."""
    question = question.lower()

    for mark in ".,!?;:":
        question = question.replace(mark, " ")

    return " ".join(question.split())


def get_fallback_response():
    """Return a friendly reply for questions the chatbot cannot match."""
    return FALLBACK_RESPONSE


def find_matching_answer(question, faq_data):
    """Find the FAQ with the most matching keywords and return its answer."""
    cleaned_question = clean_question(question)
    if not cleaned_question:
        return "Please type a question so I can try to help."

    question_words = cleaned_question.split()
    best_answer = None
    best_score = 0

    for entry in faq_data:
        score = 0
        for keyword in entry["keywords"]:
            if keyword.lower() in question_words:
                score += 1

        if score > best_score:
            best_score = score
            best_answer = entry["answer"]

    if best_answer is None:
        return get_fallback_response()

    return best_answer