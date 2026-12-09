from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from openai import APIConnectionError
from qdrant_client import QdrantClient
from sqlalchemy import select

from app.routes import documents
from app.storage import sqlite
from app.storage.qdrant import COLLECTION_NAME


@pytest.mark.parametrize("strategy", ["fixed", "paragraph"])
@pytest.mark.parametrize("extension", ["txt", "pdf"])
async def test_upload_stores_vectors_and_metadata(
    api: FastAPI,
    vector_store: QdrantClient,
    pdf_bytes: bytes,
    monkeypatch: pytest.MonkeyPatch,
    strategy: str,
    extension: str,
) -> None:
    monkeypatch.setattr(
        documents, "embed_texts", lambda texts: [[1.0] + [0.0] * 1535 for _ in texts]
    )
    content = (
        pdf_bytes
        if extension == "pdf"
        else b"The deadline is December 14.\n\nApply online."
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.post(
            "/documents",
            files={"file": (f"sample.{extension}", content)},
            data={"chunking_strategy": strategy},
        )

    assert response.status_code == 201, response.text
    body = response.json()
    UUID(body["document_id"])
    assert body["chunking_strategy"] == strategy
    assert body["chunk_count"] > 0
    assert body["chunk_count"] == body["embedding_count"]
    with sqlite.SessionFactory() as session:
        document = session.get(sqlite.Document, body["document_id"])
        assert document is not None
        assert document.status == "completed"
        assert document.chunk_count == body["chunk_count"]
        assert document.file_type == extension
        assert document.chunking_strategy == strategy

    points, _ = vector_store.scroll(COLLECTION_NAME, with_vectors=True)
    assert len(points) == body["chunk_count"]
    for point in points:
        assert point.vector == [1.0] + [0.0] * 1535
        assert point.payload is not None
        assert point.payload["document_id"] == body["document_id"]
        assert point.payload["text"]
        assert point.payload["page_number"] == (1 if extension == "pdf" else None)


@pytest.mark.parametrize(
    ("filename", "content", "strategy", "status"),
    [
        ("sample.csv", b"text", "fixed", 415),
        ("sample.txt", b"\xff", "fixed", 422),
        ("sample.txt", b" \n\t", "paragraph", 422),
        ("sample.pdf", b"not a PDF", "fixed", 422),
        ("sample.txt", b"text", "unknown", 422),
    ],
)
async def test_invalid_upload_does_not_create_metadata(
    api: FastAPI, filename: str, content: bytes, strategy: str, status: int
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.post(
            "/documents",
            files={"file": (filename, content)},
            data={"chunking_strategy": strategy},
        )
    assert response.status_code == status
    with sqlite.SessionFactory() as session:
        assert list(session.scalars(select(sqlite.Document))) == []


async def test_embedding_failure_marks_ingestion_failed_and_logs(
    api: FastAPI, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail_embedding(texts: list[str]) -> list[list[float]]:
        raise APIConnectionError(
            request=httpx.Request("POST", "https://example.test/embeddings")
        )

    monkeypatch.setattr(documents, "embed_texts", fail_embedding)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.post(
            "/documents",
            files={"file": ("sample.txt", b"Document text")},
            data={"chunking_strategy": "fixed"},
        )
    assert response.status_code == 502
    assert "OpenAI embedding failed" in caplog.text
    with sqlite.SessionFactory() as session:
        document = session.scalars(select(sqlite.Document)).one()
        assert document.status == "failed"
        assert document.chunk_count == 0
