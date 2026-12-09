import re
from collections.abc import Iterator
from typing import Literal

import tiktoken

from app.services.extraction import TextBlock

ChunkingStrategy = Literal["fixed", "paragraph"]

MAX_TOKENS = 100
OVERLAP_TOKENS = 30
tokenizer = tiktoken.get_encoding("cl100k_base")

class Chunk(TextBlock):
    chunk_index: int

def fixed_windows(text: str) -> Iterator[str]:
    tokens = tokenizer.encode_ordinary(text)
    step = MAX_TOKENS - OVERLAP_TOKENS

    for start in range(0, len(tokens), step):
        end = min(start + MAX_TOKENS, len(tokens))
        piece = tokenizer.decode(tokens[start:end], errors="ignore").strip()
        if piece:
            yield piece
        if end == len(tokens):
            break


def paragraph_chunks(text: str) -> Iterator[str]:
    pending = ""

    for paragraph in re.split(r"\r?\n(?:[ \t]*\r?\n)", text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        combined = f"{pending}\n\n{paragraph}" if pending else paragraph
        if len(tokenizer.encode_ordinary(combined)) <= MAX_TOKENS:
            pending = combined
            continue

        if pending:
            yield pending
            pending = ""

        if len(tokenizer.encode_ordinary(paragraph)) > MAX_TOKENS:
            yield from fixed_windows(paragraph)

        else:
            pending = paragraph

    if pending:
        yield pending

def chunk_document(
        blocks: list[TextBlock], strategy: ChunkingStrategy
) -> list[Chunk]:
    split = fixed_windows if strategy == "fixed" else paragraph_chunks
    chunks: list[Chunk] = []

    for block in blocks:
        for text in split(block.text):
            chunks.append(
                Chunk(
                    text=text,
                    page_number=block.page_number,
                    chunk_index=len(chunks),
                )
            )

    return chunks