import json
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient

from app.services import rag
from app.services.chunking import Chunk
from app.storage import sqlite
from app.storage.chat_memory import ChatMessage
from app.storage.qdrant import store_chunks


def test_follow_up_is_rewritten_and_only_completed_documents_are_retrieved(
    database: None, vector_store: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed_id, incomplete_id = uuid4(), uuid4()
    vector = [1.0] + [0.0] * 1535
    for document_id, text in [
        (completed_id, "Applicants can request a seven-day extension in writing."),
        (incomplete_id, "Unfinished ingestion must not be retrieved."),
    ]:
        sqlite.insert_document(document_id, "sample.txt", "txt", "paragraph")
        store_chunks(
            vector_store, document_id, [Chunk(text=text, chunk_index=0)], [vector]
        )
    sqlite.update_ingestion_status(completed_id, "completed", 1)

    model = MagicMock()
    model.__enter__.return_value = model
    model.responses.create.side_effect = [
        SimpleNamespace(output_text="Can the application deadline be extended?"),
        SimpleNamespace(
            output_text="Yes, request a seven-day extension in writing. [1]"
        ),
    ]
    monkeypatch.setattr(rag, "OpenAI", lambda: model)
    embed = MagicMock(return_value=[vector])
    monkeypatch.setattr(rag, "embed_texts", embed)
    history = [
        ChatMessage(role="user", content="When is the application deadline?"),
        ChatMessage(role="assistant", content="December 14."),
    ]
    answer = rag.answer_document_question("Can it be extended?", history, vector_store)

    embed.assert_called_once_with(["Can the application deadline be extended?"])
    rewrite_input = json.loads(model.responses.create.call_args_list[0].kwargs["input"])
    assert rewrite_input["history"] == [turn.model_dump() for turn in history]
    answer_input = json.loads(model.responses.create.call_args_list[1].kwargs["input"])
    assert len(answer_input["passages"]) == 1
    assert "seven-day extension" in answer_input["passages"][0]
    assert "Unfinished" not in answer_input["passages"][0]
    assert len(answer.sources) == 1
    assert answer.sources[0].document_id == str(completed_id)


def test_no_documents_returns_without_calling_openai(
    database: None, vector_store: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = MagicMock(side_effect=AssertionError("OpenAI should not be called"))
    monkeypatch.setattr(rag, "OpenAI", model)
    answer = rag.answer_document_question("What is the deadline?", [], vector_store)
    assert "Upload a document first" in answer.reply
    assert answer.sources == []
    model.assert_not_called()


def test_empty_retrieval_returns_fallback(
    database: None, vector_store: QdrantClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = uuid4()
    sqlite.insert_document(document_id, "sample.txt", "txt", "fixed")
    sqlite.update_ingestion_status(document_id, "completed", 1)
    model = MagicMock()
    model.__enter__.return_value = model
    monkeypatch.setattr(rag, "OpenAI", lambda: model)
    monkeypatch.setattr(rag, "embed_texts", lambda texts: [[1.0] + [0.0] * 1535])
    answer = rag.answer_document_question("What is the deadline?", [], vector_store)
    assert "couldn't find an answer" in answer.reply
    assert answer.sources == []
    model.responses.create.assert_not_called()
