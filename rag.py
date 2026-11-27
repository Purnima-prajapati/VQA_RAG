"""Small RAG helpers: chunk notes, embed them, retrieve the closest ones.

Everything lives in memory, so no database is needed.
"""
import os

import numpy as np
from google import genai
from google.genai import types

CHAT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def chunk_text(text: str, size: int = 700, overlap: int = 100) -> list[str]:
    """Split text into overlapping pieces so ideas aren't cut in half."""
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(piece)
        start += size - overlap
    return chunks


def embed(client: genai.Client, texts: list[str]) -> np.ndarray:
    """Turn texts into unit-length vectors (so a dot product = cosine similarity)."""
    vectors = []
    for i in range(0, len(texts), 50):  # the API accepts limited batch sizes
        result = client.models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 50])
        vectors.extend(e.values for e in result.embeddings)
    arr = np.array(vectors, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


class KnowledgeBase:
    def __init__(self, client: genai.Client, notes: dict[str, str]):
        self.client = client
        self.items = [(name, c) for name, text in notes.items() for c in chunk_text(text)]
        self.vectors = embed(client, [c for _, c in self.items]) if self.items else None

    def search(self, query: str, k: int = 4) -> list[tuple[str, str]]:
        if self.vectors is None:
            return []
        scores = self.vectors @ embed(self.client, [query])[0]
        best = np.argsort(scores)[::-1][:k]
        return [self.items[i] for i in best]


def _image_part(image_bytes: bytes, mime: str):
    return types.Part.from_bytes(data=image_bytes, mime_type=mime)


def describe_image(client, image_bytes: bytes, mime: str) -> str:
    """Step 1: turn the picture into text we can search with."""
    prompt = ("Describe this image for a search system: main objects, visible text, "
              "colours and setting. Keep it under 120 words.")
    reply = client.models.generate_content(
        model=CHAT_MODEL, contents=[_image_part(image_bytes, mime), prompt]
    )
    return reply.text.strip()


def answer(client, kb: KnowledgeBase, image_bytes: bytes, mime: str, question: str) -> dict:
    description = describe_image(client, image_bytes, mime)
    hits = kb.search(f"{question}\n{description}")
    context = "\n---\n".join(text for _, text in hits) or "No reference notes."

    prompt = (
        "Answer the question using the image first. Use the reference notes only if "
        "they help. If you are unsure, say so instead of guessing.\n\n"
        f"Reference notes:\n{context}\n\nQuestion: {question}"
    )
    reply = client.models.generate_content(
        model=CHAT_MODEL, contents=[_image_part(image_bytes, mime), prompt]
    )
    return {
        "answer": reply.text.strip(),
        "description": description,
        "sources": sorted({name for name, _ in hits}),
    }
