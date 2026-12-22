# Simple FAQ Chatbot

A beginner-friendly FAQ chatbot built using Python and Streamlit. It answers frequently asked questions using a locally stored JSON file and simple keyword matching.

The project also demonstrates software development and deployment practices using **pytest, Docker, GitHub Actions, Docker Hub, and Render**.

**Live Demo:** https://simple-faq-chatbot.onrender.com

## Features

- Interactive chatbot interface using Streamlit.
- Local FAQ storage using JSON.
- Keyword-based question matching.
- Automatic fallback responses for unknown questions.
- Clear Chat functionality.
- Input cleaning and validation.
- Automated testing using pytest.
- Docker containerization.
- Continuous Integration using GitHub Actions.
- Cloud deployment using Render.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Chatbot user interface |
| JSON | FAQ data storage |
| pytest | Automated testing |
| Docker | Application containerization |
| GitHub Actions | Continuous Integration |
| Docker Hub | Docker image storage |
| Render | Cloud deployment |

## Project Structure

```text
ai-beginner-projects/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
└── 01-simple-faq-chatbot/
    ├── app.py
    ├── chatbot.py
    ├── faq_data.json
    ├── requirements.txt
    ├── Dockerfile
    ├── .dockerignore
    ├── README.md
    │
    └── tests/
        └── test_chatbot.py
```

## How the Chatbot Works

1. The user enters a question in the Streamlit chat interface.
2. The application sends the question to the chatbot logic.
3. The chatbot cleans the question by converting it to lowercase and removing common punctuation.
4. It compares the words in the question with keywords stored in `faq_data.json`.
5. It selects the FAQ answer with the highest number of matching keywords.
6. If no keywords match, it returns a fallback response.
7. Streamlit displays the answer to the user.

### Architecture

```text
       User
        |
        v
  Streamlit Interface
       (app.py)
        |
        v
   Chatbot Logic
    (chatbot.py)
        |
        v
   Load FAQ Data
   (faq_data.json)
        |
        v
  Keyword Matching
        |
        v
  Matching FAQ Found?
      /       \
    Yes        No
     |          |
     v          v
  FAQ Answer  Fallback
      \         /
       \       /
        v     v
     Streamlit
        |
        v
    User sees
      answer
```

## How to Run Locally

### Requirements

- Python 3 installed
- VS Code (recommended)
- Git (optional, for cloning the repository)

### 1. Clone the repository

```bash
git clone https://github.com/Harsha070904/ai-beginner-projects.git
```

### 2. Navigate to the project folder

```bash
cd ai-beginner-projects/01-simple-faq-chatbot
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## Running Automated Tests

The project includes automated tests written using pytest.

The tests cover:

- Shipping questions.
- Order tracking.
- Return policies.
- Unknown questions.
- Empty questions.
- Question cleaning.
- Fallback responses.
- FAQ data validation.

Install pytest:

```bash
python -m pip install pytest
```

Run the tests:

```bash
python -m pytest -v
```

**Test Result:** All 8 tests passed.

## Docker Setup

Docker packages the application and its dependencies into a container so it can run consistently across different environments.

### Build the Docker image

Run inside the project directory:

```bash
docker build -t simple-faq-chatbot:1.0 .
```

### Run the container

```bash
docker run -d -p 8501:8501 --name faq-chatbot simple-faq-chatbot:1.0
```

Open:

`http://localhost:8501`

### Stop the container

```bash
docker stop faq-chatbot
```

## Docker Hub

The Docker image is published publicly on Docker Hub.

**Docker Hub Repository:**

https://hub.docker.com/r/harshitadevreddi/simple-faq-chatbot

Pull the image:

```bash
docker pull harshitadevreddi/simple-faq-chatbot:1.0
```

## CI Pipeline Using GitHub Actions

GitHub Actions automates the testing and Docker image build process whenever code is pushed to the `main` branch.

### Current CI Workflow

1. GitHub receives a code push.
2. GitHub Actions checks out the repository.
3. Python 3.10 is configured.
4. Project dependencies and pytest are installed.
5. Automated tests are executed.
6. A Docker image is built.

**Note:** Docker Hub publishing and Render deployment were configured manually. They are not yet automated in the current CI workflow.

## Cloud Deployment

The chatbot is deployed using Render.

**Live Application:**

https://simple-faq-chatbot.onrender.com

The application is packaged as a Docker image and deployed as a web service.

## Limitations

This project uses basic keyword matching rather than Artificial Intelligence or Machine Learning.

It does not currently support:

- Understanding the meaning of questions.
- Semantic search.
- Natural-language generation.
- Large Language Models (LLMs).
- Embeddings or vector databases.
- Retrieval-Augmented Generation (RAG).

The chatbot can only answer questions using the FAQs and keywords stored in its JSON file.

## Future Improvements

Possible future enhancements include:

- Semantic search.
- LLM integration.
- RAG-based document question answering.
- Vector database integration.
- Automated Docker image publishing and deployment.

## Learning Outcomes

Through this project, I learned:

- Python application development.
- Building a chatbot using Streamlit.
- Working with JSON data.
- Writing automated tests using pytest.
- Containerizing applications using Docker.
- Creating CI workflows using GitHub Actions.
- Publishing Docker images to Docker Hub.
- Deploying applications using Render.

---

**Author:** Harshita Devreddi

**GitHub:** https://github.com/Harsha070904