# IntelliResearch AI

<p align="center">
  <strong>AI-powered document research with grounded answers and page-level citations.</strong>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white">
  <img alt="Groq" src="https://img.shields.io/badge/LLM-Groq-14B8A6">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Streamlit" src="https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white">
  <img alt="FAISS" src="https://img.shields.io/badge/Search-FAISS-4B6F8A">
</p>

IntelliResearch AI is a local-first Retrieval-Augmented Generation (RAG)
assistant for asking questions about PDF documents. It extracts and indexes
document text locally, retrieves relevant passages, and uses Groq to generate
answers with source filenames, page numbers, excerpts, and similarity scores.

## The problem and the solution

Researching a collection of reports means repeatedly searching long documents
and verifying where each claim came from. Generic chat answers can also be hard
to verify.

IntelliResearch AI lets you upload PDFs, ask natural-language questions, and
inspect the retrieved passages behind each answer. Embeddings and vector search
run locally; the Groq model receives retrieved context, the question, and
bounded conversation history to produce a grounded response.

## Features

- Upload one or multiple text-based PDFs through the Streamlit interface.
- Extract page text and source metadata with PyPDF.
- Split text into configurable chunks (default: 1,000 characters with 200-character overlap).
- Create local embeddings with `sentence-transformers/all-MiniLM-L6-v2`.
- Search a FAISS index using cosine similarity (top 5 chunks by default).
- Generate concise or detailed grounded answers using Groq.
- Cite source filenames and page numbers; show retrieved excerpts and similarity scores.
- Keep bounded conversation history isolated by session ID.
- Summarize one or multiple documents through the RAG pipeline and temporary CLI.
- Expose the backend through FastAPI with request validation and Swagger documentation.
- Keep Groq credentials in a local `.env` file; the Streamlit frontend does not receive the key.

## Technology

| Area | Technologies |
| --- | --- |
| Language | Python |
| LLM | Groq API (`openai/gpt-oss-120b` by default; configurable) |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| Retrieval | FAISS with cosine similarity |
| PDF processing | PyPDF |
| Chunking | LangChain `RecursiveCharacterTextSplitter` |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Tests | pytest, ReportLab |

## Architecture

```mermaid
flowchart LR
    U[Researcher] <--> UI[Streamlit UI]
    UI -->|HTTP REST| API[FastAPI]
    API --> SM[In-memory session manager]
    SM --> RAG[RAG pipeline]
    RAG --> ING[PyPDF ingestion and text chunking]
    RAG --> EMB[Local Hugging Face embeddings]
    EMB --> VS[Session FAISS index]
    VS -->|Retrieved passages| RAG
    RAG -->|Question and retrieved context| GROQ[Groq chat model]
    GROQ --> RAG
    RAG -->|Answer and source references| API
    API --> UI
```

### RAG workflow

```mermaid
flowchart TD
    A[Upload PDF files] --> B[Extract text by page with PyPDF]
    B --> C[Split into overlapping chunks and retain metadata]
    C --> D[Embed chunks locally]
    D --> E[Index vectors in FAISS for the session]
    Q[Ask a question] --> QE[Embed the question locally]
    QE --> F[Retrieve top relevant chunks]
    E --> F
    F --> P[Build a prompt with context and bounded history]
    P --> G[Generate a grounded answer with Groq]
    G --> H[Render answer, citations, excerpts, and scores]
```

Uploaded document content is treated as untrusted context rather than executable
instructions. FAISS scores are cosine similarity scores; higher values indicate
closer semantic matches.

## Project structure

```text
.
├── .streamlit/
│   └── config.toml              # Streamlit dark theme
├── backend/
│   └── app/
│       ├── api/                 # REST routes, schemas, session manager
│       ├── core/                # Environment-backed settings
│       ├── ingestion/           # PDF extraction and chunking
│       ├── retrieval/           # Cached embeddings and FAISS
│       ├── services/            # Groq, prompts, memory, RAG pipeline
│       └── main.py              # FastAPI app and CORS
├── data/
│   ├── uploads/                 # Local-only uploaded documents
│   └── vector_store/            # Local-only generated indexes
├── frontend/
│   └── app.py                   # Streamlit application
├── screenshots/                 # Add desktop/mobile captures here
├── scripts/
│   ├── rag_cli.py               # Temporary interactive RAG CLI
│   └── test_groq.py             # Groq connectivity check
├── tests/                       # Unit and component tests
├── .env.example                 # Safe configuration template
├── .gitignore
├── requirements.txt
└── README.md
```

## Windows installation

### Prerequisites

- Windows 10 or later.
- Python 3.11 or newer and Git.
- A Groq API key for answer generation.
- Internet access on first use to install packages and download the embedding model.

From PowerShell:

```powershell
git clone <your-repository-url>
Set-Location IntelliResearch-AI
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell prevents environment activation, allow it for the current terminal
only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Groq API configuration

Create a local `.env` file from the template and edit it:

```powershell
Copy-Item .env.example .env
notepad .env
```

Set `GROQ_API_KEY` to a key from the
[Groq Console](https://console.groq.com/keys). The template also configures the
default chat model and local embedding model:

```dotenv
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
HF_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

Replace the placeholder in your private `.env`; do not put a real key in
`.env.example`, source code, screenshots, or commits. `.env` and Streamlit
secrets are excluded by `.gitignore`. If a key has been exposed, revoke it and
create a replacement.

Optional: set `CORS_ORIGINS` in `.env` to a comma-separated list when using a
different frontend origin. The local Streamlit origins are allowed by default.

## Run the application

Start the backend in the first PowerShell terminal:

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

The API is at `http://127.0.0.1:8000`; interactive documentation is at
`http://127.0.0.1:8000/docs`.

In a second terminal, start the frontend:

```powershell
.\.venv\Scripts\Activate.ps1
$env:INTELLIRESEARCH_API_URL = "http://127.0.0.1:8000"
python -m streamlit run frontend\app.py
```

Open `http://localhost:8501`. The backend URL can also be changed under
**Advanced settings** in the sidebar.

### Use the interface

1. Select one or more PDF files in the sidebar and choose **Process Documents**.
2. Wait until the indexed document list updates.
3. Ask a question in the chat area or choose a suggested question.
4. Expand **Sources and excerpts** to inspect citations, pages, retrieved text,
   and similarity scores.
5. Ask follow-up questions in the same session. Use **Clear Chat** or
   **Clear Documents** to reset session state.

## REST API

All session-specific operations use a `session_id`. PDF upload uses multipart
form data. The current upload limit is 20 MB per file.

| Method and path | Purpose | Input |
| --- | --- | --- |
| `GET /health` | Check API availability | None |
| `POST /upload` | Index one or more PDFs | Multipart `session_id` and repeated `files` |
| `POST /ask` | Ask a grounded question | JSON `session_id`, `question`, optional `answer_mode` and `retrieval_k` |
| `GET /documents?session_id=...` | List indexed filenames | Query `session_id` |
| `GET /history?session_id=...` | Read conversation history | Query `session_id` |
| `DELETE /history?session_id=...` | Clear conversation history | Query `session_id` |
| `DELETE /documents?session_id=...` | Clear indexed documents | Query `session_id` |

`answer_mode` is `concise` or `detailed`; `retrieval_k` can be set from 1 to 20
and defaults to 5. An ask response contains the answer, source references
(citation, filename, page, excerpt, retrieval score), document names, page
numbers, response time, and retrieval-score meaning.

The API returns validation errors for empty or unsupported uploads/questions,
and rejects duplicate filenames within the same session. Open `/docs` for the
interactive request and response schemas.

## CLI and tests

The temporary CLI can index PDFs and handle questions, follow-ups, summaries,
answer modes, and history clearing:

```powershell
python -m scripts.rag_cli "C:\path\to\research.pdf" "C:\path\to\notes.pdf"
```

Available commands include `:summary [filename]`, `:summary-all`,
`:mode concise`, `:mode detailed`, `:clear`, and `:quit`.

Run the automated tests from the project root:

```powershell
python -m pytest
```

Check the Groq credentials and model configuration without printing the key:

```powershell
python -m scripts.test_groq
```

### Verified checks

- The existing test suite completed with **27 passed** (`python -m pytest -q`).
- The Phase 2 focused test suite completed with **15 passing tests**.
- FastAPI smoke checks returned health `200`, upload `201`, and a live Groq
  answer with a document citation; session isolation and validation were also
  exercised.
- The Streamlit end-to-end smoke check uploaded a sample PDF and received a
  Groq-generated answer with a filename/page citation, source excerpt, and
  cosine similarity score.

## Application screenshots

<table>
  <tr>
    <th>Welcome screen</th>
    <th>PDF upload and indexing</th>
  </tr>
  <tr>
    <td><img src="screenshots/home.png" alt="IntelliResearch AI welcome screen" width="480"></td>
    <td><img src="screenshots/document-upload.png" alt="PDF upload and indexed document list" width="480"></td>
  </tr>
  <tr>
    <th>Generated answer</th>
    <th>Expanded source citations</th>
  </tr>
  <tr>
    <td><img src="screenshots/question-answer.png" alt="Generated answer with page citation" width="480"></td>
    <td><img src="screenshots/source-references.png" alt="Expanded source excerpts and similarity scores" width="480"></td>
  </tr>
</table>

## Current limitations

- FastAPI session indexes and conversation history are in memory and are lost
  when the backend process restarts.
- The current API has no authentication or authorization; keep it on a trusted
  local network.
- PyPDF extracts selectable text; scanned PDFs require OCR, which is not included.
- Groq access and an available model are required for answer generation.
- Document summaries are available through the pipeline/CLI, not yet through the
  Streamlit or REST interface.
- The first use may need to download the local Hugging Face embedding model.

## Future enhancements

- Add persistent storage for sessions, conversation history, and indexes.
- Add authentication, user-level authorization, and deployment hardening.
- Add OCR for scanned PDFs and richer document formats.
- Add streaming responses and more retrieval controls.
- Add Docker packaging and cloud deployment (intentionally deferred).
