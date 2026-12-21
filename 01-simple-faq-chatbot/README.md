# Simple FAQ Chatbot

A small FAQ chatbot that runs on your Windows computer. It uses Python, a local JSON file, and Streamlit to show a chat page in your web browser.

This project does **not** use OpenAI, Gemini, Groq, paid services, API keys, machine learning, or an internet-based AI service. The chatbot finds answers in the FAQ list saved on your computer.

## What is in this project?

```text
simple-faq-chatbot/
├── app.py             # Shows the chat page
├── chatbot.py         # Loads FAQs and finds answers
├── faq_data.json      # Stores questions, keywords, and answers
├── requirements.txt   # Lists the extra Python package needed
└── README.md          # This guide
```

- **`app.py`** uses Streamlit to show the welcome message, chat messages, question box, and Clear Chat button.
- **`chatbot.py`** cleans the question and compares its words with the FAQ keywords.
- **`faq_data.json`** is the local list of questions and answers.
- **`requirements.txt`** tells Python which package to install. In this project, that package is Streamlit.

## What you need

- A Windows computer
- Python 3 installed
- Visual Studio Code (VS Code)
- An internet connection for the one-time Streamlit installation

The chatbot itself reads its answers from the local FAQ file. It does not need an API key.

## Set up and run in VS Code

### 1. Open the project folder

In VS Code, choose **File → Open Folder...** and open the `simple-faq-chatbot` folder.

Open the built-in terminal by choosing **Terminal → New Terminal**. The commands below are for PowerShell, which is the usual VS Code terminal on Windows.

### 2. Create a project-only Python environment

Run this command in the terminal:

```powershell
python -m venv .venv
```

The `.venv` folder holds packages just for this project, keeping them separate from other Python projects.

### 3. Turn on the project environment

```powershell
.\.venv\Scripts\Activate.ps1
```

When it works, the terminal prompt starts with `(.venv)`.

### 4. Install Streamlit

```powershell
python -m pip install -r requirements.txt
```

Wait for the installation to finish and for the terminal prompt to return.

### 5. Start the chatbot

```powershell
python -m streamlit run app.py
```

Streamlit shows a local web address, usually `http://localhost:8501`. Open that address in your browser if it does not open automatically. Keep the terminal open while using the app.

To stop the chatbot, click the terminal and press **Ctrl+C**.

## How to use it

1. Type a question in the box at the bottom of the chat page.
2. Press Enter to send it.
3. Read the chatbot's reply.
4. Ask more questions in the same conversation.
5. Select **Clear Chat** to start a fresh conversation.

Try questions such as:

- `Hi`
- `How long does shipping take?`
- `How can I get a refund?`
- `Can I change my shipping address?`

## Add or change an FAQ

Open `faq_data.json` in VS Code. Each FAQ is one object with three fields:

```json
{
  "question": "What are your store hours?",
  "keywords": ["hours", "open", "opening", "closed", "time"],
  "answer": "Our online store is available all day, every day."
}
```

- **`question`** is an example of a question a person might ask.
- **`keywords`** is a list of individual words the chatbot checks for.
- **`answer`** is the reply the chatbot displays.

When adding another FAQ to the list, put a comma after the previous FAQ object. Do not put a comma after the last object. JSON uses double quotes around text, so keep the quotes and commas in the right places.

## How the matching works

The chatbot changes the typed question to lowercase, replaces common punctuation with spaces, and removes extra spaces. It then checks whether any FAQ keywords are whole words in the question. The FAQ with the most matching keywords supplies the answer. If no keyword matches, the chatbot gives a friendly fallback message. Empty questions get a request to type something.

This is **simple keyword matching, not AI**. The chatbot does not understand meaning, context, or different ways of saying the same thing. For example, it may not recognize a synonym unless that word is added to an FAQ's keywords. If two FAQs have the same number of matching keywords, the first one in the JSON file is selected.

Later, the matching could be improved with natural-language processing (NLP), which helps computers work with different forms of human language. This first version intentionally stays simple.

## Troubleshooting

- **`python` is not recognized:** Install Python 3 and reopen VS Code so the terminal can find it.
- **The terminal says the activation script is blocked:** You can run the environment's Python directly instead. Use `.venv\Scripts\python.exe -m pip install -r requirements.txt`, then `.venv\Scripts\python.exe -m streamlit run app.py`.
- **The page cannot load FAQ data:** Make sure `faq_data.json` is in the same folder as `app.py` and that the JSON has valid brackets, commas, and double quotes.
- **The chatbot gives the fallback for a question:** Check whether that question includes a whole word listed in an FAQ's `keywords`. Add a useful keyword if needed.