# AskMyDocs - AI PDF Assistant

AskMyDocs will let you upload a PDF, ask questions about it, and receive answers
grounded in passages retrieved from that PDF.

The Streamlit upload limits are three PDFs, at most 10 MB per PDF and 15 MB
combined. The app extracts pages and creates embeddings incrementally, then
keeps the FAISS index and its source documents in session memory.

## Learning stages

We are building this project one step at a time. At the end of Stage 1, this
repository contains the project folders and its Python environment setup.
Application code will be added in later stages.

## Stage 1: Set up the environment

Requirements: Python 3.10 or newer and Git.

From the repository folder in the VS Code terminal, run:

```powershell
cd askmydocs
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell says that script execution is disabled, use the Command Prompt
terminal instead:

```bat
cd askmydocs
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, choose the Python interpreter at `askmydocs/.venv`. The environment
is local to this project and should not be committed to Git.

The `.env.example` file is a template only. In Stage 7, copy it to `.env` and
put your own Groq API key in `.env`. Never share or commit `.env`.

## Stage 2: Test PDF text extraction

The PDF loader uses PyPDF to expose pages one at a time to the processing
pipeline. The compatibility helper `load_pdf` still returns a complete
`PDFDocument`; the main processing pipeline uses the streaming page interface.
From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_pdf_loader.py" -v
```

The tests create small sample PDFs while they run, so no sample document needs
to be downloaded or committed.

## Stage 3: Test text chunking

The chunker takes a `PDFDocument` returned by the PDF loader and creates
LangChain `Document` chunks with their original page numbers and PDF metadata.
From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_text_splitter.py" -v
```

## Stage 4: Test text embeddings

The embedding function uses FastEmbed and ONNX Runtime with the
`sentence-transformers/all-MiniLM-L6-v2` model. Embeddings are processed in
batches of eight by default, and the loaded model is reused in the process.
The first run downloads the model files into your local cache; later runs reuse
them. From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_embeddings.py" -v
```

## Stage 5: Test FAISS vector storage

The vector-store tests use small, known vectors so they do not need to download
the embedding model. From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_vector_store.py" -v
```

## Stage 6: Test question retrieval

The retriever embeds a question and passes its vector to the FAISS search
function. From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_retriever.py" -v
```

## Stage 7: Configure Groq

Copy `.env.example` to `.env`, then open `.env` and replace the example value
for `GROQ_API_KEY` with your own key from GroqCloud. Keep the key private and
never commit or share `.env`. `GROQ_MODEL` selects the chat model and can be
changed to another model supported by your Groq account.

The Groq tests use mocks, so they do not send API requests or spend API credits.
From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_llm.py" -v
```

## Stage 8: Complete RAG pipeline

Document processing happens once: PDF files are loaded, split into page-aware
chunks, embedded, and indexed in FAISS. The returned `ProcessedDocuments`
object can then be reused for many questions. For each question, the retriever
embeds the question and finds relevant chunks; the LLM receives only those
chunks and returns an answer with source citations.

```text
PDF file(s)
  -> open_pdf_pages
  -> iter_page_chunks
  -> iter_embedding_batches
  -> add_embeddings
  -> ProcessedDocuments (reusable)

Question + ProcessedDocuments
  -> retrieve_chunks
  -> generate_answer
  -> RAGResponse (answer + source/page references)
```

The pipeline tests mock the individual components and do not send Groq API
requests. From the `askmydocs` folder, run:

```powershell
python -m unittest discover -s tests -p "test_rag_pipeline.py" -v
```

## Stage 9: Run the Streamlit app

Create `.env` from `.env.example` if you have not already, then add your private
Groq API key to `.env`. From the `askmydocs` folder, activate the environment
and start the app:

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app\main.py
```

The app only processes selected PDFs when you click **Process Documents**. It
keeps the processed FAISS index in Streamlit's session state, so asking another
question does not process the PDFs again. Uploaded PDF contents and the `.env`
file should remain private and must not be committed to Git.

Run the complete test suite and check installed dependency consistency from
the `askmydocs` folder:

```powershell
python -m pytest tests/ -v
python -m pip check
```

The embedding unit tests use a small fake model by default so the full test
suite does not allocate the ONNX session. To run the four model-backed checks
separately, set `ASKMYDOCS_RUN_MODEL_TESTS=1` before running
`python -m pytest tests/test_embeddings.py -v`.
