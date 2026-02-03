"""Debug script - shows what OCR extracted and what is stored in the indexes."""

import json

from openai import OpenAI

from config import BM25_PATH, CHROMA_DIR, COLLECTION_NAME, OPENAI_API_KEY, PDF_DIR
from ocr import extract_text_batch
from pdf_reader import discover_pdfs, pdf_to_images

DIVIDER = "=" * 60


def check_bm25() -> None:
    """Show what is stored in the BM25 index."""
    print(f"\n{DIVIDER}")
    print("BM25 INDEX CHECK")
    print(DIVIDER)

    if not BM25_PATH.exists():
        print("BM25 index does not exist. Run `uv run python pipeline.py` first.")
        return

    data = json.loads(BM25_PATH.read_text(encoding="utf-8"))
    print(f"Chunk count: {len(data['chunk_ids'])}")

    for i, (cid, text) in enumerate(zip(data["chunk_ids"], data["texts"])):
        print(f"\n--- Chunk {i}: {cid} ---")
        print(f"Length: {len(text)} characters")
        print(f"Text (first 500 characters):\n{text[:500]}")
        if len(text) > 500:
            print("...")


def check_chroma() -> None:
    """Show what is stored in ChromaDB."""
    print(f"\n{DIVIDER}")
    print("CHROMADB CHECK")
    print(DIVIDER)

    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        collection = client.get_collection(name=COLLECTION_NAME)
        count = collection.count()
        print(f"Documents in collection '{COLLECTION_NAME}': {count}")

        if count > 0:
            results = collection.peek(limit=5)
            for i, (doc_id, doc_text) in enumerate(
                zip(results["ids"], results["documents"])
            ):
                print(f"\n--- Doc {i}: {doc_id} ---")
                print(f"Length: {len(doc_text)} characters")
                print(f"Text (first 500 characters):\n{doc_text[:500]}")
                if len(doc_text) > 500:
                    print("...")
    except Exception as e:
        print(f"ChromaDB error: {e}")


def check_ocr_live() -> None:
    """Re-run OCR on the first page of the first PDF and show the result."""
    print(f"\n{DIVIDER}")
    print("LIVE OCR CHECK (page 1 of the first PDF)")
    print(DIVIDER)

    pdfs = discover_pdfs(PDF_DIR)
    if not pdfs:
        print(f"No PDFs in {PDF_DIR}")
        return

    pdf = pdfs[0]
    print(f"PDF: {pdf.name}")

    pages = pdf_to_images(pdf)
    print(f"Pages rendered: {len(pages)}")

    client = OpenAI(api_key=OPENAI_API_KEY)
    extracted = extract_text_batch(pages[:1], client=client)

    for page in extracted:
        print(f"\n--- Page {page.page_number} ---")
        print(f"Extracted text ({len(page.text)} characters):")
        print(page.text if page.text else "WARNING: NO TEXT EXTRACTED!")


if __name__ == "__main__":
    print("RAG Debug Tool\n")

    check_bm25()
    check_chroma()

    answer = input("\n\nRun live OCR again? (page 1, costs 1 API call) [y/N]: ")
    if answer.strip().lower() == "y":
        check_ocr_live()

    print(f"\n{DIVIDER}")
    print("Debug complete")
