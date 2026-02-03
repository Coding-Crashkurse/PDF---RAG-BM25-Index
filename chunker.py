"""Split extracted page texts into chunks suitable for embedding."""

from __future__ import annotations

from dataclasses import dataclass, field

from config import CHUNK_SIZE, CHUNK_OVERLAP
from ocr import ExtractedPage


@dataclass
class Chunk:
    """A text chunk with source metadata."""

    chunk_id: str
    text: str
    metadata: dict[str, str | int] = field(default_factory=dict)


def chunk_pages(
    pages: list[ExtractedPage],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Chunk]:
    """
    Chunk strategy:
    - Group pages by file_name.
    - Concatenate all page texts per file (preserving page breaks).
    - Split into overlapping character-level windows.
    - Each chunk carries metadata: file_name, start_page, end_page.
    """
    files: dict[str, list[ExtractedPage]] = {}
    for p in pages:
        files.setdefault(p.file_name, []).append(p)

    chunks: list[Chunk] = []

    for file_name, file_pages in files.items():
        file_pages.sort(key=lambda p: p.page_number)

        segments: list[tuple[int, str]] = []
        for p in file_pages:
            if p.text:
                segments.append((p.page_number, p.text))

        if not segments:
            continue

        full_text = "\n\n".join(text for _, text in segments)

        start = 0
        chunk_idx = 0
        while start < len(full_text):
            end = start + chunk_size
            chunk_text = full_text[start:end].strip()

            if not chunk_text:
                start += chunk_size - chunk_overlap
                continue

            char_pos = 0
            start_page = segments[0][0]
            end_page = segments[-1][0]
            for page_num, seg_text in segments:
                seg_end = char_pos + len(seg_text) + 2
                if char_pos <= start < seg_end:
                    start_page = page_num
                if char_pos < end <= seg_end:
                    end_page = page_num
                char_pos = seg_end

            chunk_id = f"{file_name}::chunk_{chunk_idx:04d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    metadata={
                        "file_name": file_name,
                        "start_page": start_page,
                        "end_page": end_page,
                        "chunk_index": chunk_idx,
                    },
                )
            )

            chunk_idx += 1
            step = chunk_size - chunk_overlap
            if step <= 0:
                step = chunk_size
            start += step

    return chunks
