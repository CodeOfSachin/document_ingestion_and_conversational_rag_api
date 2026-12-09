import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID, uuid4

import fakeredis
import pytest
from sqlalchemy import func, select

from app.services import booking
from app.storage import sqlite


@pytest.fixture
def booking_model(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    client.__enter__.return_value = client
    monkeypatch.setattr(booking, "OpenAI", lambda: client)
    return client.responses.parse


def model_update(**fields: str) -> SimpleNamespace:
    values = dict.fromkeys(["name", "email", "interview_date", "interview_time"])
    values.update(fields)
    return SimpleNamespace(
        output_parsed=booking.BookingUpdate(intent="booking", **values)
    )


def test_collects_across_turns_and_confirmation_is_idempotent(
    database: None, redis_client: fakeredis.FakeRedis, booking_model: MagicMock
) -> None:
    session_id = uuid4()
    tomorrow = (datetime.now(UTC) + timedelta(days=1)).date().isoformat()
    booking_model.side_effect = [
        model_update(name="Alex"),
        model_update(
            email="alex@example.com", interview_date=tomorrow, interview_time="14:00"
        ),
    ]
    first = booking.handle_booking_turn(
        redis_client, session_id, "Book an interview. I am Alex."
    )
    assert first is not None and "email" in first
    second = booking.handle_booking_turn(
        redis_client, session_id, "alex@example.com, tomorrow at 2 pm"
    )
    assert second is not None and "Alex" in second and "confirm booking" in second
    extraction_input = json.loads(booking_model.call_args.kwargs["input"])
    assert extraction_input["has_draft"] is True
    assert "name" in extraction_input["collected_fields"]
    with sqlite.SessionFactory() as session:
        assert (
            session.scalar(select(func.count()).select_from(sqlite.InterviewBooking))
            == 0
        )

    reply, booking_id = booking.confirm_booking(redis_client, session_id)
    assert "confirmed" in reply and booking_id is not None
    repeated_reply, repeated_id = booking.confirm_booking(redis_client, session_id)
    assert "already booked" in repeated_reply and repeated_id == booking_id
    with sqlite.SessionFactory() as session:
        rows = list(session.scalars(select(sqlite.InterviewBooking)))
        assert len(rows) == 1
        assert rows[0].name == "Alex"
        assert rows[0].email == "alex@example.com"
        assert rows[0].session_id == str(session_id)
        assert rows[0].scheduled_at_utc == f"{tomorrow}T14:00:00+00:00"


@pytest.mark.parametrize(
    "missing", ["name", "email", "interview_date", "interview_time"]
)
def test_confirmation_rejects_each_missing_field(
    database: None, redis_client: fakeredis.FakeRedis, missing: str
) -> None:
    session_id = uuid4()
    values = {
        "booking_id": str(uuid4()),
        "name": "Alex",
        "email": "alex@example.com",
        "interview_date": "2099-01-01",
        "interview_time": "14:00",
    }
    del values[missing]
    redis_client.hset(booking.booking_key(session_id), mapping=values)
    reply, booking_id = booking.confirm_booking(redis_client, session_id)
    assert "complete all four" in reply and booking_id is None
    with sqlite.SessionFactory() as session:
        assert list(session.scalars(select(sqlite.InterviewBooking))) == []


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"email": "not-an-email"}, "correct"),
        ({"interview_date": "2000-01-01"}, "future interview date"),
        ({"interview_time": "25:00"}, "correct"),
    ],
)
def test_invalid_details_are_rejected(
    database: None,
    redis_client: fakeredis.FakeRedis,
    booking_model: MagicMock,
    fields: dict[str, str],
    expected: str,
) -> None:
    session_id = uuid4()
    booking_model.return_value = model_update(**fields)
    reply = booking.handle_booking_turn(redis_client, session_id, "Book an interview")
    assert reply is not None and expected in reply
    assert booking.confirm_booking(redis_client, session_id)[1] is None
    with sqlite.SessionFactory() as session:
        assert list(session.scalars(select(sqlite.InterviewBooking))) == []


def test_confirmation_rechecks_past_scheduled_time(
    database: None, redis_client: fakeredis.FakeRedis
) -> None:
    session_id = uuid4()
    redis_client.hset(
        booking.booking_key(session_id),
        mapping={
            "booking_id": str(uuid4()),
            "name": "Alex",
            "email": "alex@example.com",
            "interview_date": "2000-01-01",
            "interview_time": "14:00",
        },
    )
    reply, booking_id = booking.confirm_booking(redis_client, session_id)
    assert "future" in reply and booking_id is None


def test_confirming_without_a_draft_requests_one(
    redis_client: fakeredis.FakeRedis,
) -> None:
    reply, booking_id = booking.confirm_booking(redis_client, UUID(int=1))
    assert "start an interview booking" in reply and booking_id is None
