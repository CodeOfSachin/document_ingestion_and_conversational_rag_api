import json
import os
from datetime import date, datetime, time
from typing import Literal, cast
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

from openai import OpenAI
from pydantic import BaseModel, EmailStr, ValidationError
from redis import Redis

from app.storage.chat_memory import SESSION_TTL_SECONDS

class BookingUpdate(BaseModel):
    intent: Literal["booking", "document_question"]
    name: str | None
    email: str | None
    interview_date: str | None
    interview_time: str | None

class BookingFields(BaseModel):
    name: str | None = None
    email: EmailStr | None = None
    interview_date: date | None = None
    interview_time: time | None = None

class BookingDraft(BookingFields):
    booking_id: UUID

def handle_booking_turn(
        client: Redis, session_id: UUID, message: str
) -> str | None:
    key = f"chat: {session_id}:booking"
    existing = cast(dict[str, str], client.hgetall(key))
    zone = ZoneInfo(os.environ["BOOKING_TIMEZONE"])
    now = datetime.now(zone)

    with OpenAI() as openai_client:
        response = openai_client.responses.parse(
            model=os.environ["OPENAI_CHAT_MODEL"],
            store=False,
            instructions=(
                "Identify wheather the user wants to book an interview or ask a "
                "document question. With an active draft, treate short replies "
                "that supply booking details as booking updates. Extract fields "
                "supplied or corrected in the current message. Return null for "
                "missing or ambiguous fields. Use the supplied local date for "
                "relative dates. Format dates as YYYY-MM-DD and times as HH:MM."
            ),
            input = json.dumps({
                "message": message,
                "has_draft": bool(existing),
                "collected_fields": [
                    field for field in BookingFields.model_fields if field in existing
                ],
                "local_date": now.date().isoformat(),
                "timezone": zone.key,
            }),
            text_format=BookingUpdate,
        )

    update = response.output_parsed
    if update is None or update.intent == "document_question":
        return None

    changes: dict[str, str] = {}
    invalid: list[str] = []

    for field, value in update.model_dump(
        exclude={"intent"}, exclude_none=True
    ).items():
        if not value.strip():
            invalid.append(field)
            continue

        try:
            validated = BookingFields.model_validate({field: value.strip()})
        except ValidationError:
            invalid.append(field)
            continue

        changes[field] = validated.model_dump(mode="json")[field]

    with client.pipeline(transaction=True) as pipe:
        pipe.hsetnx(key, "booking_id", str(uuid4()))
        if changes:
            pipe.hset(key, mapping=changes)
        if invalid:
            pipe.hdel(key, *invalid)
        pipe.expire(key, SESSION_TTL_SECONDS)
        pipe.hgetall(key)
        draft = BookingDraft.model_validate(pipe.execute()[-1])

    if invalid:
        fields = ", ".join(field.replace("_", " ") for field in invalid)
        return f"Please correct the following booking details: {fields}."

    if draft.interview_date is not None:
        if draft.interview_date < now.date():
            return "Please provide a future interview date."

        if draft.interview_time is not None:
            scheduled = datetime.combine(
                draft.interview_date, draft.interview_time, tzinfo=zone
            )
            if scheduled <= now:
                return "Please provide a future interview time."

    missing = [
        field.replace("_", " ")
        for field in BookingFields.model_fields
        if getattr(draft, field) is None
    ]
    if missing:
        return f"Please provide your {', '.join(missing)}."

    return "I have all four details for your interview draft."

