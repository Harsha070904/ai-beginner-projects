# AskMyDocs – AI-Powered PDF Question Answering Assistant

**AskMyDocs** is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions in natural language. It retrieves relevant passages from uploaded documents and uses a Large Language Model (LLM) to generate context-grounded answers with source and page citations.

**Live Demo:** [Try AskMyDocs](https://askmydocs-ai-mya6.onrender.com)

**GitHub:** [View Source Code](https://github.com/Harsha070904/ai-beginner-projects/tree/main/askmydocs)

---

## 📸 Application Screenshots

### 1. Application Home Page

![AskMyDocs Home Page](screenshots/01.png)

### 2. PDF Processing

![PDF Processing](screenshots/02.png)

### 3. AI Answers with Source Citations

![AI Answer with Sources](screenshots/03.png)

---

## Overview

Reading lengthy documents and manually searching for specific information can be time-consuming.

AskMyDocs simplifies this process by combining document processing, semantic search, vector storage, and Large Language Models to provide an interactive document question-answering experience.

Users can upload multiple PDFs, process them once, and ask follow-up questions without repeatedly processing the documents.

## ✨ Key Features

- **Multiple PDF Uploads:** Upload multiple PDF documents with file count and size validation.
- **Page-wise Text Extraction:** Extract text while preserving source filenames and page metadata.
- **Intelligent Text Chunking:** Split extracted content into smaller overlapping chunks.
- **Semantic Embeddings:** Generate lightweight text embeddings using FastEmbed and ONNX Runtime.
- **Vector Similarity Search:** Retrieve relevant document passages using FAISS.
- **LLM Integration:** Generate context-grounded answers using Groq.
- **Source Citations:** Display PDF filenames and page numbers alongside answers.
- **Reusable Document Index:** Ask multiple questions without repeatedly processing uploaded PDFs.
- **Memory Optimization:** Process documents and embeddings incrementally to reduce unnecessary memory consumption.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Text Processing | LangChain |
| Embedding Model | all-MiniLM-L6-v2 |
| Embedding Framework | FastEmbed |
| Inference Runtime | ONNX Runtime |
| Vector Search | FAISS |
| Large Language Model | Groq |
| Testing | Pytest |
| Deployment | Render |

## 🏗️ System Architecture

AskMyDocs follows a Retrieval-Augmented Generation (RAG) architecture.

```mermaid
flowchart TD
    A[Upload PDF Documents] --> B[PDF Text Extraction]
    B --> C[Text Chunking]
    C --> D[FastEmbed Embeddings]
    D --> E[FAISS Vector Index]
    E --> F[Reusable Document Store]

    G[User Question] --> H[Question Embedding]
    H --> I[FAISS Similarity Search]
    E --> I
    I --> J[Retrieve Relevant Chunks]
    J --> K[Groq LLM]
    G --> K
    K --> L[Grounded Answer]
    L --> M[Source and Page Citations]
```

## ⚙️ How It Works

### 1. Document Ingestion

Users upload PDF documents through the Streamlit interface. Upload validation checks the number and size of selected files before processing.

### 2. Text Extraction

PyPDF extracts document text page by page while preserving source filenames and page metadata.

### 3. Text Chunking

Extracted text is divided into smaller overlapping chunks using LangChain's `RecursiveCharacterTextSplitter`.

**Default configuration:**
- Chunk size: 1000 characters
- Chunk overlap: 200 characters

Overlapping chunks help preserve context between adjacent text segments.

### 4. Embedding Generation

FastEmbed converts text chunks into numerical vector representations using the `all-MiniLM-L6-v2` model.

ONNX Runtime performs model inference, avoiding a PyTorch-based embedding dependency.

Embeddings are generated in batches of eight by default.

### 5. Vector Storage

FAISS stores normalized embedding vectors and supports similarity-based retrieval.

The application incrementally adds embedding batches to the vector index.

### 6. Question Retrieval

When a user asks a question:

1. The question is converted into an embedding.
2. FAISS performs similarity search.
3. The four most relevant document chunks are retrieved, or fewer when fewer are available.

### 7. Answer Generation

The retrieved passages and user question are supplied to the Groq LLM with instructions to ground the response in the provided context.

The generated answer includes source references identifying the relevant PDF filenames and page numbers.

## 🚀 Performance and Memory Optimizations

The project includes several optimizations to reduce unnecessary memory consumption, particularly when deployed in a resource-constrained environment.

- Replaced the PyTorch-based embedding approach with FastEmbed and ONNX Runtime.
- Implemented page-wise PDF text extraction.
- Generated text chunks incrementally.
- Generated embeddings in batches instead of creating one large embedding matrix in the main pipeline.
- Added embedding batches incrementally to FAISS.
- Cached the embedding model within the application process.
- Implemented upload restrictions to limit document processing workload.

**Upload limits:**

| Restriction | Maximum |
|---|---:|
| Number of PDFs | 3 |
| Individual PDF size | 10 MB |
| Combined upload size | 15 MB |

The processed FAISS index and source documents are maintained in Streamlit session memory. Actual capacity depends on document complexity, available memory, and concurrent usage.

## 💻 Installation and Local Setup

### Prerequisites

- Python 3.10.9
- Git
- Groq API key

### 1. Clone the Repository

```bash
git clone https://github.com/Harsha070904/ai-beginner-projects.git
cd ai-beginner-projects/askmydocs
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and add your Groq API key.

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL=your_supported_groq_model
```

Keep your API key private. Never commit your `.env` file to GitHub.

### 5. Run the Application

```bash
streamlit run app/main.py
```

Open the local URL displayed in your terminal.

## 🧪 Testing

The project includes automated tests covering:

- PDF extraction and validation.
- Text splitting and metadata preservation.
- Embedding generation and validation.
- FAISS indexing and similarity search.
- Question retrieval.
- Groq integration using mocks.
- End-to-end RAG processing.
- Upload count and size restrictions.

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

Check dependency consistency:

```bash
python -m pip check
```

To run the actual ONNX model-backed embedding tests:

```powershell
$env:ASKMYDOCS_RUN_MODEL_TESTS="1"
python -m pytest tests/test_embeddings.py -v
```

## ☁️ Deployment

AskMyDocs is deployed on **Render**.

**Live Application:** [https://askmydocs-ai-mya6.onrender.com](https://askmydocs-ai-mya6.onrender.com)

The deployment uses the Python version specified in `.python-version` and installs dependencies from `requirements.txt`.

## 📁 Project Structure

```text
askmydocs/
│
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── components/
│   │   ├── embeddings.py
│   │   ├── llm.py
│   │   ├── pdf_loader.py
│   │   ├── rag_pipeline.py
│   │   ├── retriever.py
│   │   ├── text_splitter.py
│   │   ├── upload_validation.py
│   │   └── vector_store.py
│   │
│   └── main.py
│
├── data/
├── screenshots/
│   ├── 01.png
│   ├── 02.png
│   └── 03.png
│
├── tests/
├── .env.example
├── .gitignore
├── .python-version
├── README.md
└── requirements.txt
```

## 🎓 Key Learning Outcomes

Through this project, I gained practical experience with:

- Understanding and implementing a complete RAG pipeline.
- Working with text embeddings and semantic search.
- Using FAISS for vector similarity retrieval.
- Integrating LLMs into document-grounded applications.
- Preserving source metadata for answer citations.
- Optimizing document processing through incremental operations.
- Managing Python dependencies and environment configurations.
- Writing automated tests for AI application components.
- Deploying an end-to-end AI application using Render.

## 🔮 Future Improvements

- Persistent vector storage across application sessions.
- Improved document processing for larger PDFs.
- Support for additional document formats.
- Better retrieval evaluation and relevance scoring.
- Document management and deletion features.
- More advanced RAG evaluation and monitoring.

---

**Built with Python, Streamlit, FAISS, FastEmbed, and Groq to explore Retrieval-Augmented Generation, semantic search, embeddings, and practical LLM application development.**