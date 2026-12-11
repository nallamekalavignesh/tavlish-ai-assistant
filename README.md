# Tavlish AI Assistant 🤖

Tavlish AI Assistant is an AI-powered chatbot built using Python and Streamlit. It answers general questions and retrieves relevant information from uploaded PDF documents using Retrieval-Augmented Generation (RAG).

## Features

- Chat with an AI assistant.
- Upload PDF documents.
- Extract text from PDF files.
- Split documents into smaller chunks.
- Generate semantic embeddings using Sentence Transformers.
- Retrieve relevant document information using cosine similarity.
- Generate responses using the Groq API.
- Maintain conversation history.
- Delete uploaded documents and refresh embeddings.
- Display retrieved document information and source details.

## Tech Stack

- Python
- Streamlit
- Sentence Transformers
- Scikit-learn
- PyPDF
- Groq API
- RAG (Retrieval-Augmented Generation)

## Project Structure

```text
tavlish-ai-assistant/
│
├── app.py
├── chatbot.py
├── rag.py
├── semantic_rag.py
├── pdf_reader.py
├── knowledge.py
├── knowledge.txt
├── documents/
├── .env
├── .gitignore
└── README.md
```

## Installation

1. Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

2. Navigate into the project:

```bash
cd tavlish-ai-assistant
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate it on Windows:

```powershell
.venv\Scripts\activate
```

5. Install dependencies:

```bash
pip install streamlit pypdf sentence-transformers scikit-learn groq python-dotenv
```

## Environment Setup

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Never upload your actual API key to GitHub.

## Run the Application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal.

## How It Works

1. User uploads a PDF document.
2. PDF text is extracted.
3. Text is divided into smaller chunks.
4. Sentence Transformer generates embeddings.
5. User asks a question.
6. Semantic search retrieves relevant chunks.
7. Retrieved context is passed to the Groq LLM.
8. The AI generates a response.

## Future Improvements

- Support additional document formats.
- Improve follow-up question understanding.
- Add persistent vector storage.
- Deploy the application online.

## Author

Vignesh Nallamekala