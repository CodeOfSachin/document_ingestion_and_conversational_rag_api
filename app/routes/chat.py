"""Chat endpoint with Redis-backed conversation history."""

from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, StringConstraints
from redis.exceptions import RedisError

from app.storage.chat_memory import load_history, save_turn

router = APIRouter()

class ChatRequest(BaseModel):
    """Validate a message and an optional session ID for continuing a chat."""

    # Trim surrounding whitespace before enforcing the message length limits.
    message: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=4000),
    ]
    session_id: UUID | None = None


class ChatResponse(BaseModel):
    """Return the reply and the session ID to reuse in later requests."""

    session_id: UUID
    reply: str


@router.post("/chat")
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Load session history, create a reply, and persist both new messages."""
    # Reuse the supplied session ID, or start a new session when it is omitted.
    session_id = body.session_id or uuid4()
    # Use the shared Redis client attached to the application's state.
    client = request.app.state.redis

    try:
        history = load_history(client, session_id)
        # This placeholder reply counts stored messages before the current turn.
        reply = f"I found {len(history)} earlier message in this session."
        # Store the user message and assistant reply together as a single turn.
        save_turn(client, session_id, body.message, reply)
    except RedisError as exc:
        # Report Redis read or write failures as temporary service unavailability.
        raise HTTPException(
            status_code=503,
            detail="Chat memory is temporarily unavailable."
        ) from exc

    return ChatResponse(session_id=session_id, reply=reply)
