"""Generate answers from retrieved context using an LLM."""

from __future__ import annotations

from openai import OpenAI

from config import CHAT_MODEL, OPENAI_API_KEY

_SYSTEM_PROMPT = """\
You are a helpful assistant that answers questions based only on the provided context.

Rules:
- Answer the question ONLY using the supplied context.
- If the context does not answer the question, say so clearly.
- Cite the source(s) (file name, page) at the end of your answer.
- Respond in the language of the question.
"""


def build_context_block(results: list[dict]) -> str:
    """Format retrieved chunks into a context block for the LLM."""
    parts: list[str] = []
    for i, r in enumerate(results, 1):
        meta = r.get("metadata", {})
        source = meta.get("file_name", "?")
        pages = f"p.{meta.get('start_page', '?')}"
        if meta.get("start_page") != meta.get("end_page"):
            pages += f"-{meta.get('end_page', '?')}"
        parts.append(f"[{i}] Source: {source} ({pages})\n{r['text']}")
    return "\n\n---\n\n".join(parts)


def generate_answer(
    query: str,
    results: list[dict],
    chat_history: list[dict[str, str]] | None = None,
    client: OpenAI | None = None,
) -> str:
    """Generate an answer grounded in the retrieved chunks."""
    if client is None:
        client = OpenAI(api_key=OPENAI_API_KEY)

    context = build_context_block(results)

    messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]

    if chat_history:
        messages.extend(chat_history)

    user_message = (
        f"Context:\n\n{context}\n\n---\n\nQuestion: {query}"
        if context
        else f"Question: {query}"
    )
    messages.append({"role": "user", "content": user_message})

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.2,
        max_tokens=2048,
    )

    return response.choices[0].message.content or ""
