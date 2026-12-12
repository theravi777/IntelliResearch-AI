"""Temporary interactive CLI for testing the complete local RAG pipeline."""

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import uuid4

from backend.app.services.rag_pipeline import (
    AnswerMode,
    RAGPipeline,
    RAGPipelineError,
    SourceReference,
)

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ask questions about one or more PDF documents."
    )
    parser.add_argument(
        "pdfs",
        nargs="+",
        type=Path,
        help="PDF file path(s) to index.",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=5,
        help="Number of relevant chunks to retrieve (default: 5).",
    )
    parser.add_argument(
        "--vector-store-dir",
        type=Path,
        help="Optional directory in which to persist the local FAISS index.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _configure_console_encoding()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        pipeline = RAGPipeline(retrieval_k=args.retrieval_k)
        chunk_count = pipeline.ingest_pdfs(
            args.pdfs,
            persist_to=args.vector_store_dir,
        )
    except (OSError, ValueError, RAGPipelineError) as error:
        print(f"Could not prepare the RAG pipeline: {error}", file=sys.stderr)
        return 1

    session_id = str(uuid4())
    answer_mode: AnswerMode = "concise"
    print(
        f"Indexed {chunk_count} chunks. Ask a question, use :summary [filename], "
        ":summary-all, :mode concise|detailed, :clear, or :quit."
    )

    while True:
        try:
            line = input("\nYou: ").strip()
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print("\nExiting.")
            return 0

        if not line:
            continue
        command, _, argument = line.partition(" ")
        argument = argument.strip()
        if command in {":quit", ":exit"}:
            return 0
        if command == ":clear":
            pipeline.clear_history(session_id)
            print("Conversation history cleared.")
            continue
        if command == ":mode":
            if argument not in {"concise", "detailed"}:
                print("Choose :mode concise or :mode detailed.")
                continue
            answer_mode = "concise" if argument == "concise" else "detailed"
            print(f"Answer mode set to {answer_mode}.")
            continue
        if command == ":summary":
            try:
                response = pipeline.summarize_documents(
                    [argument] if argument else None,
                    summary_mode=answer_mode,
                )
            except (ValueError, RAGPipelineError) as error:
                print(f"Summary failed: {error}")
                continue
            print(f"\nSummary:\n{response.summary}")
            _print_sources(response.sources)
            print(f"Response time: {response.response_time_seconds:.2f}s")
            continue
        if command == ":summary-all":
            try:
                response = pipeline.summarize_documents(summary_mode=answer_mode)
            except (ValueError, RAGPipelineError) as error:
                print(f"Summary failed: {error}")
                continue
            print(f"\nSummary:\n{response.summary}")
            _print_sources(response.sources)
            print(f"Response time: {response.response_time_seconds:.2f}s")
            continue

        try:
            response = pipeline.ask(
                line,
                session_id=session_id,
                answer_mode=answer_mode,
            )
        except (ValueError, RAGPipelineError) as error:
            logger.error("Question failed: %s", error)
            continue
        print(f"\nAssistant: {response.answer}")
        _print_sources(response.sources)
        print(f"Response time: {response.response_time_seconds:.2f}s")


def _print_sources(sources: Sequence[SourceReference]) -> None:
    if not sources:
        print("Sources: none")
        return
    print("Sources:")
    for source in sources:
        score = (
            f"cosine similarity={source.retrieval_score:.3f}"
            if source.retrieval_score is not None
            else "summary source"
        )
        print(
            f"- {source.citation} ({score})\n"
            f"  Excerpt: {source.excerpt}"
        )


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


if __name__ == "__main__":
    raise SystemExit(main())
