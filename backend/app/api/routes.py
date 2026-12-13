"""REST endpoints for document upload, grounded questions, and session state."""

import logging
import math
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from backend.app.api.schemas import (
    AskRequest,
    AskResponse,
    ClearDocumentsResponse,
    ClearHistoryResponse,
    DocumentListResponse,
    HealthResponse,
    HistoryMessageResponse,
    HistoryResponse,
    SourceReferenceResponse,
    UploadResponse,
)
from backend.app.api.request_limits import FixedWindowRateLimiter
from backend.app.api.session_manager import session_manager
from backend.app.ingestion.pdf_loader import PDFProcessingError
from backend.app.services.rag_pipeline import (
    NoDocumentsLoadedError,
    RAGGenerationError,
    RAGPipelineError,
)

logger = logging.getLogger(__name__)
router = APIRouter()
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_UPLOAD_FILES = 5
UPLOAD_CHUNK_BYTES = 1024 * 1024
REQUEST_RATE_LIMITS = {"/upload": 5, "/ask": 30}
REQUEST_RATE_WINDOW_SECONDS = 60
request_rate_limiter = FixedWindowRateLimiter(
    REQUEST_RATE_LIMITS,
    window_seconds=REQUEST_RATE_WINDOW_SECONDS,
)


def _enforce_request_limit(request: Request) -> None:
    retry_after = request_rate_limiter.check(request.url.path)
    if retry_after is not None:
        raise HTTPException(
            status_code=429,
            detail="Request limit exceeded. Try again after the current rate window.",
            headers={"Retry-After": str(math.ceil(retry_after))},
        )


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@router.post(
    "/upload",
    response_model=UploadResponse,
    status_code=201,
    dependencies=[Depends(_enforce_request_limit)],
)
async def upload_documents(
    session_id: Annotated[str, Form(min_length=1, max_length=128)],
    files: Annotated[list[UploadFile], File(description="One or more PDF files.")],
) -> UploadResponse:
    active_session_id = _normalize_session_id(session_id)
    if not files:
        raise HTTPException(status_code=422, detail="Upload at least one PDF file.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=413,
            detail=f"Upload no more than {MAX_UPLOAD_FILES} PDF files at a time.",
        )

    filenames = [_validated_filename(upload.filename) for upload in files]
    if len({name.casefold() for name in filenames}) != len(filenames):
        raise HTTPException(
            status_code=422,
            detail="Duplicate filenames are not allowed in one upload.",
        )

    try:
        with tempfile.TemporaryDirectory(prefix="intelliresearch_upload_") as folder:
            paths = await _save_uploads(files, filenames, Path(folder))
            try:
                state = session_manager.get_or_create(active_session_id)
            except ValueError as error:
                raise HTTPException(
                    status_code=503,
                    detail="Groq is not configured. Configure GROQ_API_KEY locally.",
                ) from error

            async with state.lock:
                existing_names = {
                    name.casefold() for name in state.pipeline.get_document_names()
                }
                duplicates = existing_names.intersection(
                    name.casefold() for name in filenames
                )
                if duplicates:
                    raise HTTPException(
                        status_code=409,
                        detail="A document with this filename is already indexed.",
                    )
                try:
                    chunks_indexed = await run_in_threadpool(
                        state.pipeline.ingest_pdfs,
                        paths,
                        append=True,
                    )
                except PDFProcessingError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
                except NoDocumentsLoadedError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
                except RAGPipelineError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error

                return UploadResponse(
                    session_id=active_session_id,
                    documents=state.pipeline.get_document_names(),
                    pages_indexed=state.pipeline.get_page_count(),
                    chunks_indexed=chunks_indexed,
                )
    finally:
        for upload in files:
            await upload.close()


@router.post(
    "/ask",
    response_model=AskResponse,
    dependencies=[Depends(_enforce_request_limit)],
)
async def ask(request: AskRequest) -> AskResponse:
    session_id = _normalize_session_id(request.session_id)
    state = session_manager.get(session_id)
    if state is None:
        raise HTTPException(
            status_code=409,
            detail="Upload at least one PDF for this session before asking.",
        )

    async with state.lock:
        try:
            response = await run_in_threadpool(
                state.pipeline.ask,
                request.question,
                session_id=session_id,
                answer_mode=request.answer_mode,
                retrieval_k=request.retrieval_k,
            )
        except NoDocumentsLoadedError as error:
            raise HTTPException(status_code=409, detail=str(error)) from error
        except RAGGenerationError as error:
            logger.warning("RAG answer generation failed: %s", error)
            raise HTTPException(
                status_code=502,
                detail="The language model could not generate an answer.",
            ) from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

    return AskResponse(
        session_id=response.session_id,
        answer=response.answer,
        sources=[
            SourceReferenceResponse(
                citation=source.citation,
                document_name=source.document_name,
                page_number=source.page_number,
                excerpt=source.excerpt,
                retrieval_score=source.retrieval_score,
            )
            for source in response.sources
        ],
        document_names=response.document_names,
        page_numbers=response.page_numbers,
        response_time_seconds=response.response_time_seconds,
        retrieval_score_meaning=response.retrieval_score_meaning,
    )


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    session_id: Annotated[str, Query(min_length=1, max_length=128)],
) -> DocumentListResponse:
    active_session_id = _normalize_session_id(session_id)
    state = session_manager.get(active_session_id)
    if state is None:
        documents: list[str] = []
    else:
        async with state.lock:
            documents = state.pipeline.get_document_names()
    return DocumentListResponse(
        session_id=active_session_id,
        documents=documents,
        total_documents=len(documents),
    )


@router.get("/history", response_model=HistoryResponse)
async def get_history(
    session_id: Annotated[str, Query(min_length=1, max_length=128)],
) -> HistoryResponse:
    active_session_id = _normalize_session_id(session_id)
    state = session_manager.get(active_session_id)
    if state is None:
        messages: list[HistoryMessageResponse] = []
    else:
        async with state.lock:
            messages = [
                HistoryMessageResponse(**message)
                for message in state.pipeline.get_conversation_history(
                    active_session_id
                )
            ]
    return HistoryResponse(session_id=active_session_id, messages=messages)


@router.delete("/history", response_model=ClearHistoryResponse)
async def clear_history(
    session_id: Annotated[str, Query(min_length=1, max_length=128)],
) -> ClearHistoryResponse:
    active_session_id = _normalize_session_id(session_id)
    state = session_manager.get(active_session_id)
    if state is None:
        return ClearHistoryResponse(session_id=active_session_id, cleared_messages=0)

    async with state.lock:
        previous_count = len(
            state.pipeline.get_conversation_history(active_session_id)
        )
        state.pipeline.clear_history(active_session_id)
    return ClearHistoryResponse(
        session_id=active_session_id,
        cleared_messages=previous_count,
    )


@router.delete("/documents", response_model=ClearDocumentsResponse)
async def clear_documents(
    session_id: Annotated[str, Query(min_length=1, max_length=128)],
) -> ClearDocumentsResponse:
    active_session_id = _normalize_session_id(session_id)
    state = session_manager.get(active_session_id)
    if state is None:
        return ClearDocumentsResponse(
            session_id=active_session_id,
            deleted_documents=0,
        )

    async with state.lock:
        deleted = state.pipeline.clear_documents()
    return ClearDocumentsResponse(
        session_id=active_session_id,
        deleted_documents=deleted,
    )


def _normalize_session_id(session_id: str) -> str:
    normalized = session_id.strip()
    if not normalized:
        raise HTTPException(status_code=422, detail="session_id must not be blank.")
    return normalized


def _validated_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=422, detail="Each upload needs a filename.")
    if (
        filename in {".", ".."}
        or "/" in filename
        or "\\" in filename
        or any(character in filename for character in '<>:"|?*\x00')
    ):
        raise HTTPException(status_code=422, detail="Invalid PDF filename.")
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=415, detail="Only PDF files are supported.")
    return filename


async def _save_uploads(
    uploads: Sequence[UploadFile],
    filenames: Sequence[str],
    temporary_root: Path,
) -> list[Path]:
    paths: list[Path] = []
    total_request_bytes = 0
    for index, (upload, filename) in enumerate(zip(uploads, filenames)):
        file_directory = temporary_root / str(index)
        file_directory.mkdir()
        path = file_directory / filename
        with path.open("wb") as target:
            while content := await upload.read(UPLOAD_CHUNK_BYTES):
                total_request_bytes += len(content)
                if total_request_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The upload exceeds the 20 MiB request limit.",
                    )
                target.write(content)
        if path.stat().st_size == 0:
            raise HTTPException(status_code=422, detail=f"{filename} is empty.")
        paths.append(path)
    return paths
