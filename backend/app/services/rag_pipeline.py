"""Reusable document-grounded question answering and summarization pipeline."""

import logging
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import uuid4

from groq import APIError
from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.app.ingestion.pdf_loader import load_pdfs
from backend.app.ingestion.text_splitter import split_documents
from backend.app.retrieval.embeddings import get_embeddings
from backend.app.retrieval.vector_store import (
    FAISSVectorStore,
    create_vector_store,
    save_vector_store,
)
from backend.app.services.conversation_memory import ConversationMemory
from backend.app.services.groq_llm import get_groq_chat_model
from backend.app.services.prompts import (
    ANSWER_PROMPT,
    CONCISE_ANSWER_STYLE,
    CONCISE_SUMMARY_STYLE,
    DETAILED_ANSWER_STYLE,
    DETAILED_SUMMARY_STYLE,
    QUESTION_REWRITE_PROMPT,
    SUMMARY_PROMPT,
)

logger = logging.getLogger(__name__)

AnswerMode = Literal["concise", "detailed"]
DEFAULT_RETRIEVAL_COUNT = 5
DEFAULT_MIN_SIMILARITY_SCORE = 0.2
DEFAULT_MAX_CONTEXT_CHARS = 10000
DEFAULT_SUMMARY_BATCH_CHARS = 6000
DEFAULT_EXCERPT_CHARS = 1000
SCORE_MEANING = (
    "Cosine similarity of normalized embeddings (range -1 to 1); "
    "higher scores indicate closer semantic matches."
)
INSUFFICIENT_CONTEXT_ANSWER = (
    "I couldn't find enough information in the uploaded documents to answer that."
)


class ChatModel(Protocol):
    def invoke(self, input: Any, **kwargs: Any) -> BaseMessage: ...


class RAGPipelineError(RuntimeError):
    """Raised when the document research pipeline cannot complete a request."""


class NoDocumentsLoadedError(RAGPipelineError):
    """Raised when a query or summary is requested before PDF ingestion."""


class RAGGenerationError(RAGPipelineError):
    """Raised when Groq cannot produce a response."""


@dataclass(frozen=True)
class SourceReference:
    citation: str
    document_name: str
    page_number: int
    excerpt: str
    retrieval_score: float | None


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    sources: list[SourceReference]
    document_names: list[str]
    page_numbers: list[int]
    response_time_seconds: float
    session_id: str
    retrieval_score_meaning: str = SCORE_MEANING


@dataclass(frozen=True)
class SummaryResponse:
    summary: str
    sources: list[SourceReference]
    document_names: list[str]
    page_numbers: list[int]
    response_time_seconds: float


@dataclass(frozen=True)
class _Context:
    text: str
    sources: list[SourceReference]
    references_by_label: dict[str, SourceReference]
    labels_by_source: dict[tuple[str, int], str]


class RAGPipeline:
    """Ingest PDFs, retrieve evidence, and answer or summarize with Groq."""

    def __init__(
        self,
        *,
        llm: ChatModel | None = None,
        embeddings: Embeddings | None = None,
        memory: ConversationMemory | None = None,
        retrieval_k: int = DEFAULT_RETRIEVAL_COUNT,
        min_similarity_score: float | None = DEFAULT_MIN_SIMILARITY_SCORE,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        summary_batch_chars: int = DEFAULT_SUMMARY_BATCH_CHARS,
    ) -> None:
        if retrieval_k <= 0:
            raise ValueError("retrieval_k must be greater than zero.")
        if min_similarity_score is not None and not -1 <= min_similarity_score <= 1:
            raise ValueError("min_similarity_score must be between -1 and 1.")
        if max_context_chars < 256:
            raise ValueError("max_context_chars must be at least 256.")
        if summary_batch_chars < chunk_size + 256:
            raise ValueError(
                "summary_batch_chars must be at least chunk_size + 256."
            )

        self._llm = llm or get_groq_chat_model()
        self._embeddings = embeddings or get_embeddings()
        self._memory = memory or ConversationMemory()
        self._retrieval_k = retrieval_k
        self._min_similarity_score = min_similarity_score
        self._max_context_chars = max_context_chars
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._summary_batch_chars = summary_batch_chars
        self._pages: list[Document] = []
        self._chunks: list[Document] = []
        self._vector_store: FAISSVectorStore | None = None

    def ingest_pdfs(
        self,
        pdf_paths: Iterable[str | Path],
        *,
        persist_to: str | Path | None = None,
        append: bool = False,
    ) -> int:
        """Load and index one or more PDFs; return the number of indexed chunks."""
        incoming_pages = load_pdfs(pdf_paths)
        if not incoming_pages:
            raise NoDocumentsLoadedError(
                "The supplied PDFs contain no extractable text."
            )
        pages = [*self._pages, *incoming_pages] if append else incoming_pages

        chunks = split_documents(
            pages,
            chunk_size=self._chunk_size,
            chunk_overlap=self._chunk_overlap,
        )
        if not chunks:
            raise NoDocumentsLoadedError("No text chunks were created from the PDFs.")

        vector_store = create_vector_store(chunks, self._embeddings)
        if persist_to is not None:
            save_vector_store(vector_store, persist_to)

        self._pages = pages
        self._chunks = chunks
        self._vector_store = vector_store
        logger.info("Indexed %d chunks from %d PDF pages.", len(chunks), len(pages))
        return len(chunks)

    def get_document_names(self) -> list[str]:
        """Return unique indexed PDF filenames in ingestion order."""
        return self._unique(
            self._source_metadata(document)[0] for document in self._pages
        )

    def get_page_count(self) -> int:
        """Return the number of indexed text-bearing PDF pages."""
        return len(self._pages)

    def get_chunk_count(self) -> int:
        """Return the number of indexed text chunks."""
        return len(self._chunks)

    def get_conversation_history(self, session_id: str) -> list[dict[str, str]]:
        """Expose bounded conversation turns as API-friendly role/content pairs."""
        history: list[dict[str, str]] = []
        for message in self._memory.get_history(session_id):
            role = "user" if message.type == "human" else "assistant"
            history.append({"role": role, "content": str(message.content)})
        return history

    def ask(
        self,
        question: str,
        *,
        session_id: str | None = None,
        answer_mode: AnswerMode = "concise",
        retrieval_k: int | None = None,
    ) -> RAGResponse:
        """Answer a question using retrieved PDF evidence and bounded history."""
        if not question.strip():
            raise ValueError("Question must not be empty.")
        self._validate_answer_mode(answer_mode)
        store = self._require_store()
        active_session_id = (
            str(uuid4()) if session_id is None else session_id.strip()
        )
        if not active_session_id:
            raise ValueError("session_id must not be empty.")
        top_k = retrieval_k if retrieval_k is not None else self._retrieval_k
        if top_k <= 0:
            raise ValueError("retrieval_k must be greater than zero.")

        started = time.perf_counter()
        history = self._memory.get_history(active_session_id)
        search_query = self._rewrite_follow_up(question, history) if history else question
        ranked_chunks = store.similarity_search_with_score(search_query, k=top_k)
        relevant_chunks = [
            (document, score)
            for document, score in ranked_chunks
            if self._min_similarity_score is None
            or score >= self._min_similarity_score
        ]
        context = self._format_context(relevant_chunks, self._max_context_chars)

        if not context.text:
            answer = INSUFFICIENT_CONTEXT_ANSWER
        else:
            style = (
                CONCISE_ANSWER_STYLE
                if answer_mode == "concise"
                else DETAILED_ANSWER_STYLE
            )
            prompt = ANSWER_PROMPT.format_messages(
                history=history,
                question=question,
                context=context.text,
                answer_style=style,
            )
            answer = self._invoke_model(prompt)
            answer = self._render_citations(
                answer,
                context.references_by_label,
                add_source_list=True,
            )

        self._memory.add_turn(active_session_id, question, answer)
        return RAGResponse(
            answer=answer,
            sources=context.sources,
            document_names=self._unique(
                source.document_name for source in context.sources
            ),
            page_numbers=self._unique(source.page_number for source in context.sources),
            response_time_seconds=time.perf_counter() - started,
            session_id=active_session_id,
        )

    def summarize_documents(
        self,
        document_names: Sequence[str] | None = None,
        *,
        summary_mode: AnswerMode = "concise",
    ) -> SummaryResponse:
        """Summarize one or more ingested PDFs with bounded map-reduce prompts."""
        self._validate_answer_mode(summary_mode)
        if not self._chunks:
            raise NoDocumentsLoadedError(
                "Ingest at least one text-based PDF before requesting a summary."
            )

        available_names = self._unique(
            self._source_metadata(document)[0] for document in self._pages
        )
        selected_names = (
            available_names
            if document_names is None
            else self._unique(name.strip() for name in document_names if name.strip())
        )
        if not selected_names:
            raise ValueError("Select at least one document to summarize.")
        unknown_names = set(selected_names) - set(available_names)
        if unknown_names:
            raise ValueError(
                "Unknown document name(s): " + ", ".join(sorted(unknown_names))
            )

        name_set = set(selected_names)
        selected_chunks = [
            chunk
            for chunk in self._chunks
            if self._source_metadata(chunk)[0] in name_set
        ]
        if not selected_chunks:
            raise NoDocumentsLoadedError(
                "The selected documents do not contain extractable text."
            )

        started = time.perf_counter()
        all_sources, all_labels = self._summary_source_map(selected_chunks)
        partial_summaries: list[str] = []
        used_labels: set[str] = set()
        for batch in self._pack_documents(selected_chunks):
            context = self._format_context(
                [(document, None) for document in batch],
                self._summary_batch_chars,
                labels_by_source=all_labels,
            )
            used_labels.update(context.references_by_label)
            prompt = SUMMARY_PROMPT.format_messages(
                task="Summarize this batch of source excerpts.",
                context=context.text,
                summary_style=self._summary_style(summary_mode),
            )
            partial_summaries.append(
                self._sanitize_citation_markers(
                    self._invoke_model(prompt),
                    set(context.references_by_label),
                )
            )

        summary = self._reduce_summaries(partial_summaries, summary_mode)
        summary = self._render_citations(
            summary,
            {
                label: source
                for label, source in all_sources.items()
                if label in used_labels
            },
            add_source_list=False,
        )
        sources = [
            source
            for label, source in all_sources.items()
            if label in used_labels
        ]
        return SummaryResponse(
            summary=summary,
            sources=sources,
            document_names=selected_names,
            page_numbers=self._unique(source.page_number for source in sources),
            response_time_seconds=time.perf_counter() - started,
        )

    def clear_history(self, session_id: str) -> None:
        """Clear conversation history for one session."""
        self._memory.clear(session_id)

    def clear_documents(self) -> int:
        """Remove the active index and return the number of removed PDFs."""
        document_count = len(self.get_document_names())
        self._pages = []
        self._chunks = []
        self._vector_store = None
        return document_count

    def _rewrite_follow_up(
        self,
        question: str,
        history: list[BaseMessage],
    ) -> str:
        prompt = QUESTION_REWRITE_PROMPT.format_messages(
            history=history,
            question=question,
        )
        standalone_question = self._invoke_model(prompt).strip()
        if not standalone_question:
            raise RAGGenerationError(
                "Groq returned an empty standalone question for a follow-up."
            )
        return standalone_question

    def _invoke_model(self, messages: list[BaseMessage]) -> str:
        try:
            response = self._llm.invoke(messages)
        except APIError as error:
            logger.error("Groq request failed (%s).", type(error).__name__)
            raise RAGGenerationError(
                f"Groq request failed ({type(error).__name__}). "
                "Check the API key, model availability, and network connection."
            ) from error

        content = response.content
        if isinstance(content, str):
            text = content.strip()
        elif isinstance(content, list):
            text = "\n".join(
                block
                if isinstance(block, str)
                else block["text"]
                for block in content
                if isinstance(block, str)
                or isinstance(block, dict)
                and isinstance(block.get("text"), str)
            ).strip()
        else:
            text = ""
        if not text:
            raise RAGGenerationError("Groq returned an empty response.")
        return text

    def _require_store(self) -> FAISSVectorStore:
        if self._vector_store is None:
            raise NoDocumentsLoadedError(
                "No documents are indexed. Ingest one or more PDFs first."
            )
        return self._vector_store

    def _format_context(
        self,
        entries: Sequence[tuple[Document, float | None]],
        max_chars: int,
        *,
        labels_by_source: dict[tuple[str, int], str] | None = None,
    ) -> _Context:
        assigned_labels = dict(labels_by_source or {})
        grouped_sources: dict[tuple[str, int], dict[str, Any]] = {}
        sections: list[str] = []
        current_length = 0

        for document, score in entries:
            source_name, page_number = self._source_metadata(document)
            key = (source_name, page_number)
            label = assigned_labels.get(key)
            if label is None:
                label = f"S{len(assigned_labels) + 1}"
                assigned_labels[key] = label

            header = f"[{label}] Document: {source_name} | Page: {page_number}\nExcerpt: "
            separator = "\n\n" if sections else ""
            remaining = max_chars - current_length - len(separator) - len(header)
            if remaining <= 0:
                break

            excerpt = document.page_content.strip()[:remaining]
            if not excerpt:
                continue
            sections.append(separator + header + excerpt)
            current_length += len(separator) + len(header) + len(excerpt)

            group = grouped_sources.setdefault(
                key,
                {
                    "label": label,
                    "excerpts": [],
                    "retrieval_score": None,
                },
            )
            if excerpt not in group["excerpts"]:
                group["excerpts"].append(excerpt)
            if score is not None and (
                group["retrieval_score"] is None
                or score > group["retrieval_score"]
            ):
                group["retrieval_score"] = score

        sources: list[SourceReference] = []
        references_by_label: dict[str, SourceReference] = {}
        for (source_name, page_number), group in grouped_sources.items():
            source = SourceReference(
                citation=f"[{source_name}, p. {page_number}]",
                document_name=source_name,
                page_number=page_number,
                excerpt=" … ".join(group["excerpts"])[:DEFAULT_EXCERPT_CHARS],
                retrieval_score=group["retrieval_score"],
            )
            sources.append(source)
            references_by_label[group["label"]] = source
        return _Context(
            text="".join(sections),
            sources=sources,
            references_by_label=references_by_label,
            labels_by_source={
                key: value["label"] for key, value in grouped_sources.items()
            },
        )

    def _summary_source_map(
        self,
        documents: Sequence[Document],
    ) -> tuple[dict[str, SourceReference], dict[tuple[str, int], str]]:
        grouped: dict[tuple[str, int], list[str]] = {}
        for document in documents:
            key = self._source_metadata(document)
            excerpt = document.page_content.strip()
            excerpts = grouped.setdefault(key, [])
            if excerpt and excerpt not in excerpts:
                excerpts.append(excerpt)

        references: dict[str, SourceReference] = {}
        labels: dict[tuple[str, int], str] = {}
        for index, (key, excerpts) in enumerate(grouped.items(), start=1):
            source_name, page_number = key
            label = f"S{index}"
            labels[key] = label
            references[label] = SourceReference(
                citation=f"[{source_name}, p. {page_number}]",
                document_name=source_name,
                page_number=page_number,
                excerpt=" … ".join(excerpts)[:DEFAULT_EXCERPT_CHARS],
                retrieval_score=None,
            )
        return references, labels

    def _pack_documents(self, documents: Sequence[Document]) -> list[list[Document]]:
        batches: list[list[Document]] = []
        batch: list[Document] = []
        batch_length = 0
        for document in documents:
            source_name, page_number = self._source_metadata(document)
            widest_label = f"[S{'9' * len(str(len(documents)))}]"
            header_length = len(
                f"{widest_label} Document: {source_name} | Page: {page_number}\nExcerpt: "
            )
            max_excerpt_chars = self._summary_batch_chars - header_length
            if max_excerpt_chars <= 0:
                raise ValueError(
                    "summary_batch_chars is too small for document source metadata."
                )

            parts = [document]
            if len(document.page_content) > max_excerpt_chars:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=max_excerpt_chars,
                    chunk_overlap=0,
                    add_start_index=True,
                )
                parts = splitter.split_documents([document])

            for part in parts:
                part_cost = header_length + len(part.page_content)
                separator_cost = 2 if batch else 0
                if batch and batch_length + separator_cost + part_cost > (
                    self._summary_batch_chars
                ):
                    batches.append(batch)
                    batch = []
                    batch_length = 0
                    separator_cost = 0
                batch.append(part)
                batch_length += separator_cost + part_cost
        if batch:
            batches.append(batch)
        return batches

    def _reduce_summaries(
        self,
        summaries: list[str],
        summary_mode: AnswerMode,
    ) -> str:
        if not summaries:
            raise RAGPipelineError("No summary chunks were produced.")

        current = summaries
        for _ in range(8):
            if len(current) == 1:
                return current[0]
            batches = self._pack_texts(current)
            reduced: list[str] = []
            for batch in batches:
                context = "\n\n".join(batch)
                allowed_labels = set(re.findall(r"\[(S\d+)\]", context))
                prompt = SUMMARY_PROMPT.format_messages(
                    task="Combine these partial summaries into one coherent summary.",
                    context=context,
                    summary_style=self._summary_style(summary_mode),
                )
                reduced.append(
                    self._sanitize_citation_markers(
                        self._invoke_model(prompt),
                        allowed_labels,
                    )
                )
            if len(reduced) >= len(current):
                raise RAGPipelineError(
                    "Summary reduction did not shrink; reduce summary_batch_chars "
                    "or request a more concise summary."
                )
            current = reduced

        raise RAGPipelineError("Summary reduction exceeded the maximum number of rounds.")

    def _pack_texts(self, texts: Sequence[str]) -> list[list[str]]:
        batches: list[list[str]] = []
        batch: list[str] = []
        batch_length = 0
        for text in texts:
            shortened = text
            if len(shortened) > self._summary_batch_chars:
                shortened = shortened[: self._summary_batch_chars]
                shortened = re.sub(r"\[S\d*$", "", shortened)
                logger.warning("Truncated an oversized intermediate summary.")
            if batch and batch_length + len(shortened) > self._summary_batch_chars:
                batches.append(batch)
                batch = []
                batch_length = 0
            batch.append(shortened)
            batch_length += len(shortened)
        if batch:
            batches.append(batch)
        return batches

    @staticmethod
    def _sanitize_citation_markers(text: str, allowed_labels: set[str]) -> str:
        return re.sub(
            r"(?:\[|【)(S\d+)(?:\]|】)",
            lambda match: match.group(0)
            if match.group(1) in allowed_labels
            else "",
            text,
        ).strip()

    @classmethod
    def _render_citations(
        cls,
        text: str,
        references_by_label: dict[str, SourceReference],
        *,
        add_source_list: bool,
    ) -> str:
        allowed = set(references_by_label)
        sanitized = cls._sanitize_citation_markers(text, allowed)
        rendered = re.sub(
            r"(?:\[|【)(S\d+)(?:\]|】)",
            lambda match: references_by_label[match.group(1)].citation,
            sanitized,
        )
        valid_citations = {
            reference.citation for reference in references_by_label.values()
        }
        rendered = re.sub(
            r"\[[^\]]+,\s*p(?:age)?\.?\s*\d+\]",
            lambda match: (
                match.group(0) if match.group(0) in valid_citations else ""
            ),
            rendered,
            flags=re.IGNORECASE,
        )
        if add_source_list and references_by_label:
            actual_citations = {
                reference.citation
                for reference in references_by_label.values()
                if reference.citation in rendered
            }
            if not actual_citations:
                rendered += "\n\nSources: " + ", ".join(
                    reference.citation
                    for reference in references_by_label.values()
                )
        return rendered.strip()

    @staticmethod
    def _source_metadata(document: Document) -> tuple[str, int]:
        source = document.metadata.get("source")
        page_number = document.metadata.get("page_number")
        if not isinstance(source, str) or not source.strip():
            raise RAGPipelineError("A document chunk is missing its source filename.")
        if not isinstance(page_number, int) or page_number <= 0:
            raise RAGPipelineError("A document chunk has an invalid page number.")
        return source, page_number

    @staticmethod
    def _summary_style(mode: AnswerMode) -> str:
        return (
            CONCISE_SUMMARY_STYLE
            if mode == "concise"
            else DETAILED_SUMMARY_STYLE
        )

    @staticmethod
    def _validate_answer_mode(mode: str) -> None:
        if mode not in {"concise", "detailed"}:
            raise ValueError("Mode must be 'concise' or 'detailed'.")

    @staticmethod
    def _unique[T](values: Iterable[T]) -> list[T]:
        return list(dict.fromkeys(values))
