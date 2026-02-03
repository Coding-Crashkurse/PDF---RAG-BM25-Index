"""Extract text from page images via the OpenAI Vision API."""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI

from config import OPENAI_API_KEY, VISION_MODEL
from pdf_reader import PageImage

_SYSTEM_PROMPT = (
    "You are a document digitization assistant. Your task is to accurately "
    "transcribe all visible text from the provided document image. "
    "Return ONLY the raw transcribed text. Preserve the original structure "
    "including paragraphs and line breaks. Do not add any commentary."
)


def _is_refusal(text: str) -> bool:
    """Check if the response is a refusal rather than extracted text.

    Only triggers when the entire response is short and starts with a
    refusal phrase. Long responses that happen to contain these words
    in the document text are not flagged.
    """
    if len(text) > 200:
        return False

    lower = text.strip().lower()
    refusal_starts = [
        "i'm sorry",
        "i can't assist",
        "i cannot assist",
        "i'm unable",
        "sorry, i can't",
        "sorry, i cannot",
        "i apologize",
    ]
    return any(lower.startswith(r) for r in refusal_starts)


@dataclass
class ExtractedPage:
    """OCR result for one page."""

    file_name: str
    page_number: int
    text: str


def extract_text(page: PageImage, client: OpenAI | None = None) -> ExtractedPage:
    """Send a single page image to the Vision API and return extracted text."""
    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    response = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Please transcribe all text visible in this document image.",
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{page.image_b64}",
                            "detail": "high",
                        },
                    },
                ],
            },
        ],
        max_tokens=4096,
        temperature=0.0,
    )

    text = response.choices[0].message.content or ""

    if _is_refusal(text):
        print(
            f"    WARNING: OCR refused for {page.file_name} page {page.page_number}: {text[:80]}"
        )
        text = ""

    return ExtractedPage(
        file_name=page.file_name,
        page_number=page.page_number,
        text=text.strip(),
    )


def extract_text_batch(
    pages: list[PageImage], client: OpenAI | None = None
) -> list[ExtractedPage]:
    """Process a list of page images sequentially."""
    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    results: list[ExtractedPage] = []
    for page in pages:
        result = extract_text(page, client=client)
        results.append(result)
    return results
