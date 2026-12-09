from uuid import uuid4

import fakeredis

from app.storage.chat_memory import (
    MAX_MESSAGES,
    SESSION_TTL_SECONDS,
    load_history,
    save_turn,
)


def test_history_is_ordered_bounded_and_isolated(
    redis_client: fakeredis.FakeRedis,
) -> None:
    session_id = uuid4()
    for index in range(12):
        save_turn(redis_client, session_id, f"question {index}", f"answer {index}")
    history = load_history(redis_client, session_id)
    assert len(history) == MAX_MESSAGES
    assert history[0].role == "user"
    assert history[0].content == "question 2"
    assert history[-1].role == "assistant"
    assert history[-1].content == "answer 11"
    assert load_history(redis_client, uuid4()) == []
    assert 0 < redis_client.ttl(f"chat:{session_id}:messages") <= SESSION_TTL_SECONDS


def test_new_turn_refreshes_expiry(redis_client: fakeredis.FakeRedis) -> None:
    session_id = uuid4()
    save_turn(redis_client, session_id, "question", "answer")
    key = f"chat:{session_id}:messages"
    redis_client.expire(key, 1)
    save_turn(redis_client, session_id, "follow-up", "reply")
    assert redis_client.ttl(key) > SESSION_TTL_SECONDS - 10
