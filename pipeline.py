"""
Ingest pipeline - orchestrates the full flow:

    PDF files -> page images -> OCR text -> chunks -> vector store + BM25 index
"""

from __future__ import annotations

import sys

from openai import OpenAI

from config import OPENAI_API_KEY, PDF_DIR, BM25_PATH
from pdf_reader import discover_pdfs, pdf_to_images
from ocr import extract_text_batch
from chunker import chunk_pages, Chunk
from vector_store import get_or_create_collection, add_chunks
from bm25_index import build_and_save_index


def _log(msg: str) -> None:
    print(f"[ingest] {msg}", flush=True)


def run_ingest() -> list[Chunk]:
    """Run the full ingest pipeline and return all chunks."""
    pdfs = discover_pdfs(PDF_DIR)
    if not pdfs:
        _log(f"No PDFs found in {PDF_DIR}. Please place PDFs there.")
        sys.exit(1)

    _log(f"{len(pdfs)} PDF(s) found in {PDF_DIR}")

    client = OpenAI(api_key=OPENAI_API_KEY)
    all_pages = []

    for pdf_path in pdfs:
        _log(f"  Processing {pdf_path.name} - rendering pages...")
        page_images = pdf_to_images(pdf_path)
        _log(f"     {len(page_images)} page(s)")

        _log("     Running OCR...")
        extracted = extract_text_batch(page_images, client=client)
        all_pages.extend(extracted)
        _log(f"     {sum(1 for e in extracted if e.text)} page(s) with text")

    _log("Splitting text into chunks...")
    chunks = chunk_pages(all_pages)
    _log(f"  {len(chunks)} chunk(s) created")

    _log("Saving chunks to ChromaDB...")
    collection = get_or_create_collection()
    add_chunks(collection, chunks, client=client)
    _log(f"  {len(chunks)} chunks in ChromaDB")

    _log("Building BM25 index...")
    build_and_save_index(chunks, BM25_PATH)
    _log(f"  BM25 index saved -> {BM25_PATH}")

    _log("Ingest finished!")
    return chunks


def main() -> None:
    """Entry point for ingest."""
    if not OPENAI_API_KEY:
        print("OPENAI_API_KEY is not set. Please create a .env file.")
        sys.exit(1)
    run_ingest()


if __name__ == "__main__":
    main()
