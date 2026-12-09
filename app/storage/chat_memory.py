from typing import Literal, cast
from uuid import UUID

from pydantic import BaseModel
from redis import Redis

MAX_MESSAGES = 20
SESSION_TTL_SECONDS = 24 * 60 * 60

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


def load_history(client: Redis, session_id: UUID) -> list[ChatMessage]:
    key = f"chat:{session_id}:messages"
    entries = cast(list[str], client.lrange(key, 0, -1))
    return [ChatMessage.model_validate_json(entry) for entry in entries]


def save_turn(
        client: Redis, session_id: UUID, message: str, reply: str
) -> None:
    """Keep each turn together, retain only recent messages, and expire inactive history."""
    key = f"chat:{session_id}:messages"
    user_message = ChatMessage(role="user", content=message)
    assistant_message = ChatMessage(role="assistant", content=reply)

    with client.pipeline(transaction=True) as pipe:
        pipe.rpush(
            key,
            user_message.model_dump_json(),
            assistant_message.model_dump_json(),
        )
        pipe.ltrim(key, -MAX_MESSAGES, -1)
        pipe.expire(key, SESSION_TTL_SECONDS)
        pipe.execute()