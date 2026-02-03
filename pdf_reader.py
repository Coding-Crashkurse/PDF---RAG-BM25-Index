"""Read PDFs and convert each page to a base64-encoded PNG image."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF


@dataclass
class PageImage:
    """One rendered PDF page."""

    file_name: str
    page_number: int  # 1-based
    image_b64: str  # base64-encoded PNG


def pdf_to_images(pdf_path: Path, dpi: int = 200) -> list[PageImage]:
    """Render every page of *pdf_path* as a PNG and return base64 strings."""
    doc = fitz.open(pdf_path)
    pages: list[PageImage] = []

    for idx, page in enumerate(doc):
        zoom = dpi / 72
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)
        png_bytes = pix.tobytes("png")
        b64 = base64.b64encode(png_bytes).decode()

        pages.append(
            PageImage(
                file_name=pdf_path.name,
                page_number=idx + 1,
                image_b64=b64,
            )
        )

    doc.close()
    return pages


def discover_pdfs(directory: Path) -> list[Path]:
    """Return all PDF files in *directory* (non-recursive)."""
    return sorted(directory.glob("*.pdf"))
