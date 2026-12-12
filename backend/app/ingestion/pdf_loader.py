"""PDF-to-LangChain-document loading utilities."""

import logging
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader
from langchain_core.documents import Document
from pypdf.errors import PyPdfError

logger = logging.getLogger(__name__)


class PDFProcessingError(ValueError):
    """Raised when a PDF cannot be read or processed."""


class UnsupportedDocumentError(PDFProcessingError):
    """Raised when an input is not a PDF file."""


def load_pdf(file_path: str | Path) -> list[Document]:
    """Extract non-empty pages from a PDF with source and 1-based page metadata."""
    path = Path(file_path)
    if path.suffix.lower() != ".pdf":
        raise UnsupportedDocumentError(f"Unsupported document type: {path.name}")
    if not path.is_file():
        raise PDFProcessingError(f"PDF file does not exist: {path}")

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise PDFProcessingError(f"Encrypted PDF is not supported: {path.name}")

        pages: list[Document] = []
        for page_number, page in enumerate(reader.pages, start=1):
            try:
                text = (page.extract_text() or "").strip()
            except PyPdfError as error:
                raise PDFProcessingError(
                    f"Could not extract page {page_number} from {path.name}."
                ) from error

            if text:
                pages.append(
                    Document(
                        page_content=text,
                        metadata={"source": path.name, "page_number": page_number},
                    )
                )
            else:
                logger.warning("Skipping empty-text page %d in %s.", page_number, path.name)

    except PDFProcessingError:
        raise
    except (PyPdfError, OSError, ValueError) as error:
        raise PDFProcessingError(f"Could not read PDF {path.name}.") from error

    if not pages:
        logger.warning("PDF contains no extractable text: %s", path.name)
    return pages


def load_pdfs(file_paths: Iterable[str | Path]) -> list[Document]:
    """Load pages from multiple PDFs, failing explicitly on an invalid input."""
    documents: list[Document] = []
    for file_path in file_paths:
        documents.extend(load_pdf(file_path))
    return documents
