from collections.abc import Iterator
from io import BytesIO
from pathlib import Path

import fakeredis
import httpx
import pytest
from fastapi import FastAPI
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from qdrant_client import QdrantClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.routes import chat, documents
from app.storage import sqlite
from app.storage.qdrant import ensure_collection


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "test-model")
    monkeypatch.setenv("BOOKING_TIMEZONE", "UTC")

    def block_network(*args: object, **kwargs: object) -> None:
        raise AssertionError("Tests must mock external HTTP requests")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", block_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block_network)


@pytest.fixture
def database(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    path = tmp_path / "documents.db"
    engine = create_engine(f"sqlite:///{path}")
    monkeypatch.setattr(sqlite, "DB_PATH", path)
    monkeypatch.setattr(sqlite, "engine", engine)
    monkeypatch.setattr(sqlite, "SessionFactory", sessionmaker(engine))
    sqlite.init_metadata_db()
    yield
    engine.dispose()


@pytest.fixture
def redis_client() -> Iterator[fakeredis.FakeRedis]:
    with fakeredis.FakeRedis(decode_responses=True) as client:
        yield client


@pytest.fixture
def vector_store() -> Iterator[QdrantClient]:
    client = QdrantClient(":memory:")
    try:
        ensure_collection(client)
        yield client
    finally:
        client.close()


@pytest.fixture
def api(
    database: None, redis_client: fakeredis.FakeRedis, vector_store: QdrantClient
) -> FastAPI:
    # Exercise the real routers with isolated storage, without production startup.
    app = FastAPI()
    app.include_router(documents.router)
    app.include_router(chat.router)
    app.state.redis = redis_client
    app.state.qdrant = vector_store
    return app


@pytest.fixture
def pdf_bytes() -> bytes:
    writer = PdfWriter()
    page = writer.add_blank_page(width=612, height=792)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    content = DecodedStreamObject()
    content.set_data(
        b"BT /F1 12 Tf 72 720 Td (The application deadline is December 14.) Tj ET"
    )
    page[NameObject("/Contents")] = content
    stream = BytesIO()
    writer.write(stream)
    return stream.getvalue()
