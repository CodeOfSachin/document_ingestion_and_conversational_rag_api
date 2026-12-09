from collections.abc import Callable, Iterator

import pytest

from app.services.chunking import (
    MAX_TOKENS,
    chunk_document,
    fixed_windows,
    paragraph_chunks,
    tokenizer,
)
from app.services.extraction import TextBlock


@pytest.mark.parametrize("split", [fixed_windows, paragraph_chunks])
def test_empty_input_has_no_chunks(split: Callable[[str], Iterator[str]]) -> None:
    assert list(split(" \n\t")) == []


@pytest.mark.parametrize("separator", ["\n\n", "\r\n\r\n", "\n \t\n"])
def test_paragraphs_are_packed_and_single_line_breaks_preserved(separator: str) -> None:
    assert list(
        paragraph_chunks(f"First line.\nSecond line.{separator}Next paragraph.")
    ) == ["First line.\nSecond line.\n\nNext paragraph."]


def test_paragraphs_that_do_not_fit_remain_whole() -> None:
    first = "alpha " * 60
    second = "beta " * 60
    assert list(paragraph_chunks(f"{first}\n\n{second}")) == [
        first.strip(),
        second.strip(),
    ]


@pytest.mark.parametrize("split", [fixed_windows, paragraph_chunks])
def test_oversized_text_is_bounded_and_reaches_the_end(
    split: Callable[[str], Iterator[str]],
) -> None:
    text = " ".join(f"item{i:04d}" for i in range(180))
    chunks = list(split(text))
    assert len(chunks) > 1
    assert all(
        0 < len(tokenizer.encode_ordinary(chunk)) <= MAX_TOKENS for chunk in chunks
    )
    assert chunks[0].startswith("item0000")
    assert chunks[-1].endswith("item0179")
    # A complete word near the first boundary must also appear in the next window.
    assert chunks[0].split()[-2] in chunks[1].split()


def test_chunk_indices_are_global_and_pages_preserved() -> None:
    chunks = chunk_document(
        [
            TextBlock(text="First page", page_number=1),
            TextBlock(text="Second page", page_number=2),
        ],
        "paragraph",
    )
    assert [(chunk.chunk_index, chunk.page_number, chunk.text) for chunk in chunks] == [
        (0, 1, "First page"),
        (1, 2, "Second page"),
    ]
