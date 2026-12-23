# AI Projects Portfolio

A collection of hands-on projects focused on Python development, Artificial Intelligence, Generative AI, and practical software engineering.

This repository documents my journey of learning and building AI-powered applications, from foundational chatbot development to Retrieval-Augmented Generation (RAG) systems.

My focus is on developing practical solutions, understanding the underlying technologies, and applying software engineering practices throughout the development lifecycle.

---

## 🚀 Projects

### 01. Simple FAQ Chatbot

**A Python-based FAQ chatbot built with Streamlit and keyword matching.**

An interactive chatbot that answers frequently asked questions using locally stored JSON data. It cleans user input, matches keywords against predefined FAQs, and provides fallback responses when no suitable answer is found.

<badge color="success">Live Demo</badge>

[Try Simple FAQ Chatbot](https://simple-faq-chatbot.onrender.com)

**Key Features**
- Interactive Streamlit chatbot interface.
- JSON-based FAQ storage.
- Keyword-based question matching.
- Input cleaning and validation.
- Automatic fallback responses.
- Clear Chat functionality.
- Automated testing with pytest.
- Docker containerization.
- GitHub Actions CI workflow.
- Docker Hub image publishing.
- Render cloud deployment.

**Technology Stack:** Python, Streamlit, JSON, Pytest, Docker, GitHub Actions, Docker Hub, Render.

**Project Links:**
- [Source Code](./01-simple-faq-chatbot/)
- [Project Documentation](./01-simple-faq-chatbot/README.md)
- [Docker Hub Image](https://hub.docker.com/r/harshitadevreddi/simple-faq-chatbot)

---

### 02. AskMyDocs – AI-Powered PDF Question Answering Assistant

**An end-to-end Retrieval-Augmented Generation (RAG) application for interacting with PDF documents using natural language.**

AskMyDocs allows users to upload PDF documents, ask questions, and receive context-grounded answers generated using an LLM, with source and page citations.

<badge color="success">Live Demo</badge>

[Try AskMyDocs](https://askmydocs-ai-mya6.onrender.com)

**Key Features**
- Multiple PDF document uploads with validation.
- Page-wise PDF text extraction.
- Intelligent text chunking with overlapping context.
- Text embeddings using FastEmbed.
- ONNX Runtime-based model inference.
- Semantic similarity search using FAISS.
- Groq LLM integration.
- Context-grounded answer generation.
- Source citations with PDF filenames and page numbers.
- Incremental document and embedding processing.
- Memory optimization for deployment.
- Automated testing with pytest.

**Technology Stack:** Python, Streamlit, PyPDF, LangChain, FastEmbed, ONNX Runtime, FAISS, Groq, Pytest, Render.

**Project Links:**
- [Source Code](./askmydocs/)
- [Project Documentation](./askmydocs/README.md)

---

## 🛠️ Technologies & Tools

| Category | Technologies |
|---|---|
| Programming | Python |
| AI & Generative AI | LLM Integration, RAG |
| NLP & Text Processing | LangChain |
| Embeddings | FastEmbed, all-MiniLM-L6-v2 |
| Vector Search | FAISS |
| LLM Provider | Groq |
| Application Development | Streamlit |
| PDF Processing | PyPDF |
| Testing | Pytest |
| Containerization | Docker |
| CI | GitHub Actions |
| Container Registry | Docker Hub |
| Deployment | Render |
| Development Tools | Git, GitHub, VS Code |

*Technologies listed above are used across different projects, not necessarily in every project.*

---

## 📂 Repository Structure

```text
ai-beginner-projects/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── 01-simple-faq-chatbot/
│   ├── tests/
│   ├── app.py
│   ├── chatbot.py
│   ├── faq_data.json
│   ├── Dockerfile
│   ├── requirements.txt
│   └── README.md
│
├── askmydocs/
│   ├── .streamlit/
│   ├── app/
│   ├── screenshots/
│   ├── tests/
│   ├── .env.example
│   ├── requirements.txt
│   └── README.md
│
├── .gitignore
└── README.md
```

---

## 🎯 Learning Objectives

Through these projects, I am developing practical skills in:

- Python application development and problem-solving.
- Building interactive applications using Streamlit.
- Understanding chatbot logic and question-answering systems.
- Working with JSON data and document processing.
- Understanding embeddings, semantic search, and vector databases.
- Building RAG pipelines and integrating Large Language Models.
- Writing automated tests and improving application reliability.
- Containerizing applications with Docker.
- Implementing CI workflows using GitHub Actions.
- Deploying and maintaining cloud-hosted applications.

---

## 🔮 What's Next?

This repository is continuously evolving as I explore more areas of AI engineering.

Planned areas of exploration include:

- Machine Learning applications.
- Advanced RAG architectures.
- LLM-powered applications.
- Agentic AI and automation.
- AI application evaluation and monitoring.
- Practical AI solutions for real-world problems.

---

## 👩‍💻 About Me

I'm a Computer Science and Engineering graduate specializing in Artificial Intelligence, interested in building practical AI solutions and developing my skills as an AI Engineer.

**Career Interests:** AI Engineer | Junior AI Engineer | Python Developer

I enjoy learning new technologies, experimenting with ideas, and transforming concepts into working applications.

**GitHub:** [Harsha070904](https://github.com/Harsha070904)

---

**Thanks for visiting my repository!**

Always learning. Always building. Growing one project at a time. 🚀