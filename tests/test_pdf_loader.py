from io import BytesIO

import pytest
from langchain_core.documents import Document
from reportlab.pdfgen.canvas import Canvas

from backend.app.ingestion.pdf_loader import (
    PDFProcessingError,
    UnsupportedDocumentError,
    load_pdf,
    load_pdfs,
)


def create_pdf(path, page_texts: list[str]) -> None:
    output = BytesIO()
    canvas = Canvas(output)
    for text in page_texts:
        canvas.drawString(72, 720, text)
        canvas.showPage()
    canvas.save()
    path.write_bytes(output.getvalue())


def test_extracts_pages_with_source_and_page_metadata(tmp_path) -> None:
    pdf_path = tmp_path / "research.pdf"
    create_pdf(pdf_path, ["first page text", "second page text"])

    documents = load_pdf(pdf_path)

    assert documents == [
        Document(
            page_content="first page text",
            metadata={"source": "research.pdf", "page_number": 1},
        ),
        Document(
            page_content="second page text",
            metadata={"source": "research.pdf", "page_number": 2},
        ),
    ]


def test_loads_multiple_pdf_documents(tmp_path) -> None:
    first = tmp_path / "first.pdf"
    second = tmp_path / "second.pdf"
    create_pdf(first, ["alpha"])
    create_pdf(second, ["beta"])

    documents = load_pdfs([first, second])

    assert [document.metadata["source"] for document in documents] == [
        "first.pdf",
        "second.pdf",
    ]


def test_skips_empty_pdf_and_blank_pages(tmp_path) -> None:
    blank_pdf = tmp_path / "blank.pdf"
    create_pdf(blank_pdf, [""])

    assert load_pdf(blank_pdf) == []


def test_rejects_unsupported_and_corrupt_files(tmp_path) -> None:
    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("not a PDF", encoding="utf-8")
    corrupt = tmp_path / "corrupt.pdf"
    corrupt.write_bytes(b"not a PDF")

    with pytest.raises(UnsupportedDocumentError):
        load_pdf(unsupported)
    with pytest.raises(PDFProcessingError):
        load_pdf(corrupt)
