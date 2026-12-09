from uuid import UUID, uuid4

import fakeredis
import httpx
import pytest
from fastapi import FastAPI
from qdrant_client import QdrantClient
from redis.exceptions import RedisError

from app.routes import chat
from app.services.rag import RagAnswer
from app.storage.chat_memory import ChatMessage, load_history


async def test_chat_reuses_session_and_passes_history(
    api: FastAPI, redis_client: fakeredis.FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(chat, "handle_booking_turn", lambda *args: None)
    seen_history: list[list[ChatMessage]] = []

    def answer(
        message: str, history: list[ChatMessage], qdrant: QdrantClient
    ) -> RagAnswer:
        seen_history.append(history)
        return RagAnswer(reply="The deadline is December 14.")

    monkeypatch.setattr(chat, "answer_document_question", answer)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        first = await client.post("/chat", json={"message": "When is the deadline?"})
        assert first.status_code == 200
        session_id = first.json()["session_id"]
        second = await client.post(
            "/chat", json={"message": "Can it be extended?", "session_id": session_id}
        )
        fresh = await client.post("/chat", json={"message": "Another question"})

    assert second.status_code == fresh.status_code == 200
    assert second.json()["session_id"] == session_id
    assert fresh.json()["session_id"] != session_id
    assert [len(history) for history in seen_history] == [0, 2, 0]
    assert seen_history[1][0].content == "When is the deadline?"
    assert len(load_history(redis_client, UUID(session_id))) == 4


@pytest.mark.parametrize(
    "body",
    [
        {"message": "  "},
        {"message": "x" * 4001},
        {"message": "hi", "session_id": "invalid"},
    ],
)
async def test_invalid_chat_request_is_rejected(
    api: FastAPI, body: dict[str, str]
) -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.post("/chat", json=body)
    assert response.status_code == 422


async def test_redis_failure_returns_503(
    api: FastAPI, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_history(*args: object) -> list[ChatMessage]:
        raise RedisError("Unavailable")

    monkeypatch.setattr(chat, "load_history", fail_history)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.post("/chat", json={"message": "Hello"})
    assert response.status_code == 503


async def test_confirm_booking_returns_booking_id_and_saves_turn(
    api: FastAPI, redis_client: fakeredis.FakeRedis, monkeypatch: pytest.MonkeyPatch
) -> None:
    booking_id = uuid4()
    monkeypatch.setattr(
        chat, "confirm_booking", lambda *args: ("Confirmed", booking_id)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=api), base_url="http://test"
    ) as client:
        response = await client.post("/chat", json={"message": "confirm booking"})
    assert response.status_code == 200
    assert response.json()["booking_id"] == str(booking_id)
    history = load_history(redis_client, UUID(response.json()["session_id"]))
    assert [turn.content for turn in history] == ["confirm booking", "Confirmed"]
