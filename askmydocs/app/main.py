"""Streamlit user interface for AskMyDocs."""

import hashlib

import streamlit as st

from app.components.llm import GroqRequestError, MissingGroqAPIKeyError
from app.components.pdf_loader import PDFLoaderError
from app.components.rag_pipeline import (
    EmptyDocumentError,
    ProcessedDocuments,
    SourceReference,
    ask_question,
    process_pdfs,
)
from app.components.upload_validation import validate_uploaded_files


st.set_page_config(
    page_title="AskMyDocs - AI PDF Assistant",
    page_icon="📚",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(120, 130, 150, 0.18);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _initialise_session_state() -> None:
    """Create the session values the app needs on its first run."""
    if "processed_documents" not in st.session_state:
        st.session_state.processed_documents = None
    if "processed_upload_signature" not in st.session_state:
        st.session_state.processed_upload_signature = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def _file_digest(uploaded_file: object) -> str:
    """Hash uploaded content via a buffer view or bounded reads."""
    digest = hashlib.sha256()
    get_buffer = getattr(uploaded_file, "getbuffer", None)
    if callable(get_buffer):
        digest.update(get_buffer())
        return digest.hexdigest()

    tell = getattr(uploaded_file, "tell", None)
    seek = getattr(uploaded_file, "seek", None)
    read = getattr(uploaded_file, "read", None)
    if not callable(tell) or not callable(seek) or not callable(read):
        raise ValueError("An uploaded file cannot be read safely.")

    original_position = tell()
    try:
        seek(0)
        while True:
            block = read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    finally:
        seek(original_position)
    return digest.hexdigest()


def _upload_signature(uploaded_files: list) -> tuple[tuple[str, str], ...]:
    """Identify the selected files so an old index is not used for new PDFs."""
    return tuple(
        (
            uploaded_file.name,
            _file_digest(uploaded_file),
        )
        for uploaded_file in uploaded_files
    )


def _render_sources(sources: list[SourceReference]) -> None:
    """Show the source pages and passages below an answer."""
    if not sources:
        return

    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            location = source.source
            if source.page_number is not None:
                location += f" — page {source.page_number}"
            st.markdown(f"**{location}**")
            st.markdown(f"> {source.passage}")


_initialise_session_state()

st.title("AskMyDocs – AI PDF Assistant")
st.write(
    "Upload one or more PDFs, process them once, then ask questions. "
    "Answers are based on passages found in your documents."
)

with st.sidebar:
    st.header("Your documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Choose up to 3 PDFs, each no larger than 10 MB (15 MB combined).",
    )
    uploaded_files = uploaded_files or []

    upload_validation = validate_uploaded_files(uploaded_files)
    current_signature = (
        _upload_signature(uploaded_files)
        if upload_validation.is_valid and uploaded_files
        else None
    )
    for uploaded_file in uploaded_files:
        file_size_mb = uploaded_file.size / (1024 * 1024)
        st.caption(f"📄 {uploaded_file.name} — {file_size_mb:.1f} MB")

    if (
        st.session_state.processed_documents is not None
        and (
            not upload_validation.is_valid
            or current_signature != st.session_state.processed_upload_signature
        )
    ):
        st.session_state.processed_documents = None
        st.session_state.processed_upload_signature = None
        st.session_state.chat_history = []
        st.info("Your selected PDFs changed. Process them to start a new chat.")

    for validation_error in upload_validation.errors:
        st.warning(validation_error)

    process_clicked = st.button(
        "Process Documents",
        type="primary",
        disabled=not uploaded_files or not upload_validation.is_valid,
        use_container_width=True,
    )
    if process_clicked:
        try:
            with st.status(
                "Processing selected PDFs...",
                expanded=True,
            ) as processing_status:
                processing_status.update(
                    label=(
                        "Extracting pages, creating chunks, and embedding "
                        "in small batches..."
                    ),
                    state="running",
                )
                processed_documents = process_pdfs(uploaded_files)
                processing_status.update(
                    label="PDF processing and indexing complete.",
                    state="complete",
                )
            st.session_state.processed_documents = processed_documents
            st.session_state.processed_upload_signature = current_signature
            st.session_state.chat_history = []
            st.success(
                f"Processed {len(processed_documents.document_names)} PDF(s) "
                f"into {processed_documents.chunk_count} text chunks."
            )
        except (
            PDFLoaderError,
            EmptyDocumentError,
            ValueError,
            TypeError,
            OSError,
            RuntimeError,
        ) as error:
            st.session_state.processed_documents = None
            st.session_state.processed_upload_signature = None
            st.error(f"Could not process the selected PDFs: {error}")

    if st.session_state.processed_documents is not None:
        st.subheader("Processed")
        for document_name in st.session_state.processed_documents.document_names:
            st.caption(f"✓ {document_name}")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.chat_history = []
        st.rerun()

processed_documents: ProcessedDocuments | None = (
    st.session_state.processed_documents
)

if processed_documents is None:
    st.info("Upload PDF files and select **Process Documents** before asking a question.")
else:
    st.success(
        f"Ready to answer questions about {len(processed_documents.document_names)} "
        f"processed PDF(s)."
    )

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            _render_sources(message.get("sources", []))

question = st.chat_input(
    "Ask a question about your PDFs...",
    disabled=processed_documents is None,
)
if question and processed_documents is not None:
    st.session_state.chat_history.append(
        {"role": "user", "content": question}
    )
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching your PDFs and preparing an answer..."):
                response = ask_question(question, processed_documents)
            st.markdown(response.answer)
            _render_sources(response.sources)
            st.session_state.chat_history.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                }
            )
        except MissingGroqAPIKeyError:
            st.error(
                "The Groq API key is not configured. Copy `.env.example` to "
                "`.env` and add your key there."
            )
        except GroqRequestError as error:
            st.error(f"Could not get an answer from Groq: {error}")
        except (ValueError, TypeError) as error:
            st.error(f"Could not answer that question: {error}")
