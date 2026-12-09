"""Chat endpoint with Redis-backed conversation history."""

from typing import Annotated
from uuid import UUID, uuid4

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, StringConstraints
from redis.exceptions import RedisError

from openai import APIError

from app.storage.chat_memory import load_history, save_turn
from app.services.rag import RagAnswer, answer_document_question
from app.services.booking import handle_booking_turn, confirm_booking

router = APIRouter()

class ChatRequest(BaseModel):
    """Validate a message and an optional session ID for continuing a chat."""

    # Trim surrounding whitespace before enforcing the message length limits.
    message: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=4000),
    ]
    session_id: UUID | None = None


class ChatResponse(RagAnswer):
    session_id: UUID
    booking_id: UUID | None = None


@router.post("/chat")
def chat(body: ChatRequest, request: Request) -> ChatResponse:
    """Load session history, create a reply, and persist both new messages."""
    session_id = body.session_id or uuid4()
    redis_client = request.app.state.redis
    

    try:
        history = load_history(redis_client, session_id)

        booking_id: UUID | None = None

        if body.message.strip().casefold() == "confirm booking":
            reply, booking_id = confirm_booking(redis_client, session_id)
            answer = RagAnswer(reply=reply)
        else:    
            booking_reply = handle_booking_turn(redis_client, session_id, body.message)
            if booking_reply is None:
                answer = answer_document_question(
                                                    body.message, history, request.app.state.qdrant
                                                )
            else:
                answer= RagAnswer(reply=booking_reply)                
        save_turn(redis_client, session_id, body.message, answer.reply)
    except RedisError as exc:
        raise HTTPException(
            status_code=503,
            detail="Chat memory is temporarily unavailable."
        ) from exc
    except APIError as exc:
        raise HTTPException(
            status_code=502,
            detail="OpenAI could not generate a chat response."
        )

    return ChatResponse(
        session_id=session_id, 
        reply=answer.reply,
        sources=answer.sources,
        booking_id=booking_id
        )
