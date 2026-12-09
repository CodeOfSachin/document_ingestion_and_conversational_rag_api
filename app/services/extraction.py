from typing import BinaryIO

from pydantic import BaseModel
from pypdf import PdfReader


class TextBlock(BaseModel):
    text: str
    page_number: int | None = None


def extract_text(stream: BinaryIO, extension: str) -> list[TextBlock]:
    if extension == ".txt":
        text = stream.read().decode("utf-8-sig").strip()
        return [TextBlock(text=text, page_number=None)] if text else []

    reader = PdfReader(stream)
    blocks = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            blocks.append(TextBlock(text=text, page_number=page_number))

    return blocks
