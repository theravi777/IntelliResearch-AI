"""Streamlit interface for the IntelliResearch AI FastAPI backend."""

import hashlib
import html
import os
import time
import uuid

import requests
import streamlit as st
from streamlit.runtime.uploaded_file_manager import UploadedFile

from frontend.ui_helpers import (
    CONNECTION_RETRY_INTERVAL_SECONDS,
    STARTING_BACKEND_MESSAGE,
    backend_connection_state,
    check_backend,
    normalize_latex_markdown,
)

DEFAULT_API_URL = os.getenv(
    "INTELLIRESEARCH_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")
BACKEND_CONNECT_TIMEOUT_SECONDS = 75
REQUEST_TIMEOUT = (BACKEND_CONNECT_TIMEOUT_SECONDS, 240)

st.set_page_config(
    page_title="IntelliResearch AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #0B1120;
        --sidebar: #111827;
        --card: #1E293B;
        --accent: #14B8A6;
        --text: #F8FAFC;
        --muted: #94A3B8;
        --line: #334155;
    }
    html, body, [data-testid="stApp"], [data-testid="stAppViewContainer"] {
        background: var(--bg);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        background: var(--sidebar);
        border-right: 1px solid #253247;
    }
    [data-testid="stSidebar"] > div:first-child {
        background: var(--sidebar);
    }
    h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {
        color: var(--text);
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #172235;
        border: 1px dashed #52647a;
        border-radius: 12px;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: var(--text);
    }
    [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--accent);
    }
    .block-container {
        max-width: 1480px;
        padding: 1rem clamp(1rem, 3vw, 2.5rem) 5rem;
    }
    [data-testid="stVerticalBlock"] {
        gap: 0.7rem;
    }
    .brand-mark {
        color: var(--accent);
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        text-transform: uppercase;
    }
    .hero {
        padding: 0.1rem 0 0.35rem;
    }
    .hero h1 {
        color: var(--text);
        font-size: clamp(1.75rem, 3.5vw, 2.55rem);
        letter-spacing: -0.045em;
        margin: 0.2rem 0 0.1rem;
    }
    .hero p {
        color: var(--muted);
        font-size: 0.95rem;
        margin: 0;
    }
    .eyebrow {
        color: var(--accent);
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
    }
    .welcome-card {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 14px;
        margin: 0.2rem 0 0.3rem;
        padding: 0.9rem 1.1rem;
    }
    .welcome-card h2 {
        color: var(--text);
        font-size: 1.15rem;
        margin: 0 0 0.25rem;
    }
    .welcome-card p {
        color: var(--muted);
        margin: 0;
    }
    .connection-indicator {
        align-items: center;
        color: var(--muted);
        display: flex;
        font-size: 0.78rem;
        gap: 0.5rem;
        margin: 0.35rem 0 0.2rem;
    }
    .connection-dot {
        background: #22C55E;
        border-radius: 50%;
        box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.12);
        height: 0.48rem;
        width: 0.48rem;
    }
    .connection-dot.offline {
        background: #F87171;
        box-shadow: 0 0 0 3px rgba(248, 113, 113, 0.12);
    }
    .document-list {
        display: grid;
        gap: 0.35rem;
        max-height: 190px;
        overflow-y: auto;
    }
    .document-item {
        align-items: flex-start;
        background: var(--card);
        border: 1px solid #263449;
        border-radius: 9px;
        color: #CBD5E1;
        display: flex;
        font-size: 0.78rem;
        gap: 0.5rem;
        line-height: 1.35;
        overflow-wrap: anywhere;
        padding: 0.45rem 0.55rem;
    }
    .document-icon {
        color: var(--accent);
        flex: 0 0 auto;
    }
    .source-excerpt {
        background: var(--bg);
        border: 1px solid #334155;
        border-radius: 9px;
        color: #CBD5E1;
        font-family: inherit;
        font-size: 0.9rem;
        line-height: 1.55;
        overflow-wrap: anywhere;
        padding: 0.65rem 0.8rem;
        white-space: pre-wrap;
    }
    [data-testid="stChatMessage"] {
        background: var(--card);
        border: 1px solid #29384D;
        border-radius: 14px;
        margin-bottom: 0.35rem;
        padding: 0.7rem 0.9rem;
    }
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        color: var(--text);
    }
    [data-testid="stExpander"] {
        background: #172235;
        border: 1px solid #334155;
        border-radius: 11px;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: var(--text);
    }
    [data-testid="stChatInput"] {
        background: var(--card);
        border: 1px solid #475569;
        border-radius: 14px;
        padding: 0.1rem 0.25rem;
    }
    [data-testid="stChatInput"] textarea {
        color: var(--text);
        min-height: 44px !important;
        max-height: 120px !important;
        padding: 0.65rem 0.8rem !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--muted);
        opacity: 1;
    }
    [data-testid="stBottom"] {
        background: linear-gradient(transparent, var(--bg) 24%);
    }
    [data-testid="stBottomBlockContainer"] {
        padding-bottom: 0.65rem !important;
        padding-top: 0.35rem !important;
    }
    div.stButton > button {
        background: var(--card);
        border: 1px solid #334155;
        border-radius: 12px;
        color: var(--text);
        min-height: 48px;
        transition: border-color 120ms ease, background 120ms ease;
        white-space: normal;
    }
    div.stButton > button p {
        line-height: 1.35;
        overflow: visible !important;
        text-overflow: clip !important;
        white-space: normal !important;
    }
    [data-testid="stHorizontalBlock"] [data-testid="stButton"] > button {
        min-height: 64px;
        text-align: left;
    }
    div.stButton > button:hover {
        background: #26364B;
        border-color: var(--accent);
        color: var(--text);
    }
    div.stButton > button:disabled {
        background: #1E293B !important;
        border-color: #334155 !important;
        color: #CBD5E1 !important;
        cursor: not-allowed;
        opacity: 1 !important;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background: var(--accent);
        border-color: var(--accent);
        color: #0B1120;
        font-weight: 700;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"]:hover {
        background: #2DD4BF;
        border-color: #2DD4BF;
        color: #0B1120;
    }
    [data-testid="stSidebar"] div.stButton > button[kind="primary"]:disabled {
        background: #1E293B !important;
        border-color: #334155 !important;
        color: #CBD5E1 !important;
    }
    .small-note {
        color: var(--muted);
        font-size: 0.78rem;
    }
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] * {
        color: var(--muted) !important;
    }
    @media (max-width: 760px) {
        .block-container {
            padding: 0.75rem 0.75rem 4.5rem;
        }
        .hero h1 {
            font-size: 1.8rem;
        }
        .welcome-card {
            padding: 0.8rem 0.9rem;
        }
        [data-testid="stHorizontalBlock"] {
            display: grid !important;
            gap: 0.45rem !important;
            grid-template-columns: 1fr !important;
        }
        [data-testid="stHorizontalBlock"] > div {
            min-width: 0 !important;
            width: 100% !important;
        }
        [data-testid="stSidebar"] {
            min-width: min(86vw, 320px) !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=10, show_spinner=False)
def _fetch_documents(api_url: str, session_id: str) -> tuple[list[str], str | None]:
    try:
        response = requests.get(
            f"{api_url}/documents",
            params={"session_id": session_id},
            timeout=(BACKEND_CONNECT_TIMEOUT_SECONDS, 10),
        )
        response.raise_for_status()
        payload = response.json()
    except requests.RequestException:
        return [], "Could not load indexed documents from the backend."
    except ValueError:
        return [], "The backend returned an invalid document-list response."

    if not isinstance(payload, dict):
        return [], "The backend returned an invalid document-list response."
    documents = payload.get("documents")
    if not isinstance(documents, list) or not all(
        isinstance(name, str) for name in documents
    ):
        return [], "The backend returned an invalid document list."
    return documents, None


def _response_error(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None
    detail = payload.get("detail") if isinstance(payload, dict) else None
    if isinstance(detail, str) and detail:
        return detail
    if isinstance(detail, list):
        messages = [
            item.get("msg", "Invalid request")
            for item in detail
            if isinstance(item, dict)
        ]
        if messages:
            return "; ".join(messages)
    return f"Backend request failed (HTTP {response.status_code})."


def _file_fingerprint(uploaded_file: UploadedFile) -> str:
    return hashlib.sha256(uploaded_file.getvalue()).hexdigest()


def _render_sources(message: dict) -> None:
    sources = message.get("sources", [])
    if not sources:
        return
    with st.expander(f"Sources and excerpts · {len(sources)}"):
        for source in sources:
            score = source.get("retrieval_score")
            if isinstance(score, (float, int)):
                score_text = f"Cosine similarity: **{score:.3f}** (higher is closer)"
            else:
                score_text = "Similarity score unavailable"
            st.markdown(
                f"**{source.get('document_name', 'Document')} · "
                f"page {source.get('page_number', '?')}**"
            )
            st.caption(score_text)
            excerpt = source.get("excerpt", "")
            if excerpt:
                st.markdown(
                    f'<div class="source-excerpt">{html.escape(excerpt)}</div>',
                    unsafe_allow_html=True,
                )


def _ask_question(
    api_url: str,
    session_id: str,
    question: str,
    answer_mode: str,
) -> dict:
    response = requests.post(
        f"{api_url}/ask",
        json={
            "session_id": session_id,
            "question": question,
            "answer_mode": answer_mode,
        },
        timeout=REQUEST_TIMEOUT,
    )
    if not response.ok:
        raise RuntimeError(_response_error(response))
    try:
        payload = response.json()
    except ValueError as error:
        raise RuntimeError("The backend returned an invalid answer response.") from error
    if not isinstance(payload, dict):
        raise RuntimeError("The backend returned an invalid answer response.")
    if not isinstance(payload.get("answer"), str):
        raise RuntimeError("The backend returned an invalid answer.")
    return payload


def _start_backend_retry(api_url: str) -> None:
    st.session_state.backend_online = False
    st.session_state.connection_retry_started_at = time.monotonic()
    st.session_state.connection_retry_active = bool(api_url)
    st.session_state.backend_status = (
        STARTING_BACKEND_MESSAGE if api_url else "Enter a backend URL."
    )


def _render_connection_indicator() -> None:
    backend_online = st.session_state.backend_online
    indicator_class = (
        "connection-dot" if backend_online else "connection-dot offline"
    )
    status_text = (
        "Backend connected"
        if backend_online
        else st.session_state.backend_status
    )
    st.markdown(
        '<div class="connection-indicator">'
        f'<span class="{indicator_class}"></span>'
        f"<span>{html.escape(status_text)}</span>"
        "</div>",
        unsafe_allow_html=True,
    )


@st.fragment(run_every=f"{CONNECTION_RETRY_INTERVAL_SECONDS}s")
def _render_backend_monitor(api_url: str) -> None:
    _render_connection_indicator()
    st.info(STARTING_BACKEND_MESSAGE)
    with st.spinner("Checking the backend connection..."):
        result = check_backend(api_url)
    backend_online, retry_active, status = backend_connection_state(
        result,
        st.session_state.connection_retry_started_at,
        time.monotonic(),
    )
    st.session_state.backend_online = backend_online
    st.session_state.connection_retry_active = retry_active
    st.session_state.backend_status = status
    if backend_online:
        _fetch_documents.clear()
    if not retry_active:
        st.rerun()


@st.fragment
def _render_backend_status(api_url: str) -> None:
    if api_url and st.session_state.backend_online:
        with st.spinner("Checking the backend connection..."):
            result = check_backend(api_url)
        if result.connected:
            st.session_state.backend_status = "Backend connected"
        elif result.retryable:
            _start_backend_retry(api_url)
            st.rerun()
        else:
            st.session_state.backend_online = False
            st.session_state.backend_status = result.message

    _render_connection_indicator()
    if st.session_state.backend_online:
        return
    st.error(st.session_state.backend_status)
    if api_url and st.button("Retry Connection", key="retry_backend_connection"):
        _start_backend_retry(api_url)
        st.rerun()


if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())
if "messages" not in st.session_state:
    st.session_state.messages = []
if "processed_uploads" not in st.session_state:
    st.session_state.processed_uploads = set()
if "uploader_revision" not in st.session_state:
    st.session_state.uploader_revision = 0
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "answer_mode" not in st.session_state:
    st.session_state.answer_mode = "concise"
if "api_url" not in st.session_state:
    st.session_state.api_url = DEFAULT_API_URL
if "backend_online" not in st.session_state:
    st.session_state.backend_online = False
if "backend_status" not in st.session_state:
    st.session_state.backend_status = STARTING_BACKEND_MESSAGE
if "connection_retry_active" not in st.session_state:
    st.session_state.connection_retry_active = False
if "connection_retry_started_at" not in st.session_state:
    st.session_state.connection_retry_started_at = time.monotonic()
if "connection_api_url" not in st.session_state:
    st.session_state.connection_api_url = None
if "indexed_documents" not in st.session_state:
    st.session_state.indexed_documents = []

with st.sidebar:
    st.markdown('<div class="brand-mark">IntelliResearch AI</div>', unsafe_allow_html=True)
    st.markdown("### Research workspace")
    with st.expander("Advanced settings", expanded=False):
        api_url_input = st.text_input(
            "Backend URL",
            key="api_url",
            help="FastAPI base URL. Defaults to http://127.0.0.1:8000.",
        )
    api_url = api_url_input.strip().rstrip("/")
    if st.session_state.connection_api_url != api_url:
        if st.session_state.connection_api_url is not None:
            st.session_state.indexed_documents = []
            st.session_state.processed_uploads = set()
        st.session_state.connection_api_url = api_url
        _start_backend_retry(api_url)

    if api_url and st.session_state.connection_retry_active:
        _render_backend_monitor(api_url)
    else:
        _render_backend_status(api_url)
    backend_online = st.session_state.backend_online

    st.divider()
    st.markdown("#### Add research documents")
    uploaded_files = st.file_uploader(
        "Choose PDF documents",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_revision}",
        max_upload_size=20,
        help="Upload one or more text-based PDF files.",
    )
    process_clicked = st.button(
        "Process Documents",
        type="primary",
        use_container_width=True,
        disabled=not backend_online or not uploaded_files,
    )
    if process_clicked and uploaded_files:
        indexed_names, fetch_error = _fetch_documents(
            api_url,
            st.session_state.session_id,
        )
        if fetch_error:
            st.error(fetch_error)
            if fetch_error == "Could not load indexed documents from the backend.":
                _start_backend_retry(api_url)
                st.rerun()
        else:
            indexed_name_keys = {name.casefold() for name in indexed_names}
            new_files = []
            seen_names: set[str] = set()
            seen_fingerprints = set(st.session_state.processed_uploads)
            for uploaded_file in uploaded_files:
                name_key = uploaded_file.name.casefold()
                fingerprint = _file_fingerprint(uploaded_file)
                if name_key in seen_names:
                    st.warning(f"Skipped duplicate filename: {uploaded_file.name}")
                    continue
                seen_names.add(name_key)
                if name_key in indexed_name_keys or fingerprint in seen_fingerprints:
                    st.info(f"Already indexed: {uploaded_file.name}")
                    continue
                new_files.append(uploaded_file)
                seen_fingerprints.add(fingerprint)

            if new_files:
                request_files = [
                    (
                        "files",
                        (
                            uploaded_file.name,
                            uploaded_file.getvalue(),
                            "application/pdf",
                        ),
                    )
                    for uploaded_file in new_files
                ]
                try:
                    with st.spinner("Reading PDFs and building the research index..."):
                        response = requests.post(
                            f"{api_url}/upload",
                            data={"session_id": st.session_state.session_id},
                            files=request_files,
                            timeout=REQUEST_TIMEOUT,
                        )
                    if not response.ok:
                        st.error(_response_error(response))
                    else:
                        try:
                            result = response.json()
                        except ValueError:
                            result = None
                        if not isinstance(result, dict):
                            st.error("The backend returned an invalid upload response.")
                        else:
                            st.session_state.processed_uploads.update(
                                _file_fingerprint(uploaded_file)
                                for uploaded_file in new_files
                            )
                            _fetch_documents.clear()
                            st.success(
                                f"Indexed {result.get('pages_indexed', 0)} pages "
                                f"from {len(new_files)} document(s)."
                            )
                            st.rerun()
                except requests.RequestException:
                    st.error("Upload failed. Check the backend connection and retry.")
                    _start_backend_retry(api_url)
                    st.rerun()
                except ValueError:
                    st.error("The backend returned an invalid upload response.")
            else:
                st.info("There are no new PDF documents to process.")

    indexed_documents = list(st.session_state.indexed_documents)
    documents_error = None
    if api_url and backend_online:
        indexed_documents, documents_error = _fetch_documents(
            api_url,
            st.session_state.session_id,
        )
        if documents_error == "Could not load indexed documents from the backend.":
            _start_backend_retry(api_url)
            st.rerun()
        if documents_error is None:
            st.session_state.indexed_documents = indexed_documents
        else:
            indexed_documents = list(st.session_state.indexed_documents)
    if documents_error:
        st.caption(documents_error)
    st.markdown(f"#### Indexed documents · {len(indexed_documents)}")
    if indexed_documents:
        document_items = "".join(
            '<div class="document-item">'
            '<span class="document-icon">📄</span>'
            f"<span>{html.escape(name)}</span></div>"
            for name in indexed_documents
        )
        st.markdown(
            f'<div class="document-list">{document_items}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption("No documents indexed for this session yet.")

    st.divider()
    st.markdown("#### Conversation")
    clear_chat = st.button(
        "Clear Chat",
        use_container_width=True,
    )
    if clear_chat:
        try:
            response = requests.delete(
                f"{api_url}/history",
                params={"session_id": st.session_state.session_id},
                timeout=10,
            )
            if not response.ok:
                st.error(_response_error(response))
            else:
                st.session_state.messages = []
                st.session_state.pending_question = None
                st.rerun()
        except requests.RequestException:
            st.error("Could not clear conversation history from the backend.")
            _start_backend_retry(api_url)
            st.rerun()

    clear_documents = st.button(
        "Clear Documents",
        use_container_width=True,
        disabled=not indexed_documents or not backend_online,
    )
    if clear_documents:
        try:
            response = requests.delete(
                f"{api_url}/documents",
                params={"session_id": st.session_state.session_id},
                timeout=10,
            )
            if not response.ok:
                st.error(_response_error(response))
            else:
                st.session_state.processed_uploads = set()
                st.session_state.indexed_documents = []
                st.session_state.uploader_revision += 1
                _fetch_documents.clear()
                st.success("Indexed documents cleared.")
                st.rerun()
        except requests.RequestException:
            st.error("Could not clear indexed documents from the backend.")
            _start_backend_retry(api_url)
            st.rerun()

    st.markdown(
        '<div class="small-note">Your Groq API key stays in the backend.</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Your document research workspace</div>
      <h1>IntelliResearch AI</h1>
      <p>AI-Powered Document Research Assistant</p>
    </div>
    """,
    unsafe_allow_html=True,
)

backend_online = st.session_state.backend_online
if not backend_online:
    if st.session_state.connection_retry_active:
        st.info(STARTING_BACKEND_MESSAGE)
    else:
        st.warning(st.session_state.backend_status)

if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-card">
          <h2>Research with confidence.</h2>
          <p>Ask questions grounded in your PDFs, with page-level citations and
          source excerpts for every answer.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Try a research question")
    suggestions = [
        "🔎  What are the key findings?",
        "📌  What evidence supports the conclusion?",
        "⚠️  Which limitations are noted?",
    ]
    columns = st.columns(3)
    for index, (column, suggestion) in enumerate(zip(columns, suggestions)):
        if column.button(
            suggestion,
            key=f"suggestion_{index}",
            use_container_width=True,
            disabled=not backend_online or not indexed_documents,
        ):
            st.session_state.pending_question = suggestion
            st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        content = message["content"]
        if message["role"] == "assistant":
            content = normalize_latex_markdown(content)
        st.markdown(content)
        if message["role"] == "assistant":
            _render_sources(message)
            response_time = message.get("response_time_seconds")
            if response_time is not None:
                st.caption(f"Response generated in {response_time:.2f}s")

question_from_chat = st.chat_input(
    "Ask a question about your documents...",
    disabled=not backend_online or not indexed_documents,
)
question = st.session_state.pending_question or question_from_chat
if question:
    st.session_state.pending_question = None
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching your documents and preparing an answer..."):
            try:
                result = _ask_question(
                    api_url,
                    st.session_state.session_id,
                    question,
                    st.session_state.answer_mode,
                )
            except requests.RequestException:
                error_message = (
                    "I couldn't reach the research backend. Check its URL and "
                    "try again."
                )
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )
                _start_backend_retry(api_url)
                st.rerun()
            except RuntimeError as error:
                error_message = f"I couldn't answer that yet: {error}"
                st.error(error_message)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_message}
                )
            else:
                assistant_message = {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result.get("sources", []),
                    "response_time_seconds": result.get("response_time_seconds"),
                }
                st.markdown(
                    normalize_latex_markdown(assistant_message["content"])
                )
                _render_sources(assistant_message)
                if assistant_message["response_time_seconds"] is not None:
                    st.caption(
                        "Response generated in "
                        f"{assistant_message['response_time_seconds']:.2f}s"
                    )
                st.session_state.messages.append(assistant_message)
