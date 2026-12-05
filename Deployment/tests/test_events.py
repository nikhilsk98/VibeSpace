"""Product event lines (swipe, session_end, room_completed)."""

from __future__ import annotations

import io
import json

import pytest

from app import events
from app.logging_utils import JsonLogger


def test_swipe_event_fields_and_hashing() -> None:
    fields = events.swipe_event(
        session_id="s1",
        uid="firebase-uid",
        mood="cozy",
        action="love",
        movie_id=42,
        position=3,
        retriever="two_tower",
        retriever_version="tt-1",
        ranker="lightgbm",
        ranker_version=None,
        room_id="r1",
        features={"retrieval_score": 0.123456789},
    )
    assert fields["event"] == "swipe" and fields["liked"] is True and fields["ranker_version"] == "none"
    assert fields["user"] != "firebase-uid" and len(fields["user"]) == 16
    assert fields["user"] == events.user_hash("firebase-uid") != events.user_hash("firebase-uid", salt="x")
    assert fields["room_id"] == "r1" and fields["features"] == {"retrieval_score": 0.123457}
    plain = events.swipe_event(
        session_id="s1",
        uid="u",
        mood="cozy",
        action="skip",
        movie_id=1,
        position=0,
        retriever="dna",
        retriever_version=None,
        ranker="score",
        ranker_version=None,
    )
    assert plain["liked"] is False and "room_id" not in plain and "features" not in plain
    with pytest.raises(ValueError):
        events.swipe_event(
            session_id="s",
            uid="u",
            mood="m",
            action="maybe",
            movie_id=1,
            position=0,
            retriever="dna",
            retriever_version=None,
            ranker="score",
            ranker_version=None,
        )


def test_session_and_room_events_are_logged() -> None:
    buffer = io.StringIO()
    log = JsonLogger(stream=buffer)
    events.emit(
        log,
        events.session_end_event(
            session_id="s1",
            uid="u",
            mood="cozy",
            swipes=12,
            likes=5,
            duration_seconds=95.44,
            retriever="dna",
            ranker="score",
        ),
    )
    events.emit(log, events.room_completed_event(room_id="r1", members=3, swipes=30, matches=2))
    first, second = (json.loads(line) for line in buffer.getvalue().splitlines())
    assert first["event"] == "session_end" and first["duration_seconds"] == 95.4 and first["severity"] == "INFO"
    assert second == {**second, "event": "room_completed", "members": 3, "matches": 2}
