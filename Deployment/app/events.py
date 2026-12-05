"""Structured product events for monitoring the recommender (one JSON log line each, standard library only).

The v2 endpoints write these lines through :class:`app.logging_utils.JsonLogger`; the log-based metrics in
``deploy/monitoring/metrics/`` and ``monitoring/recsys_quality.py`` read them. Field names are the contract
between the API and monitoring:

| event            | fields                                                                                   |
|------------------|------------------------------------------------------------------------------------------|
| ``swipe``        | session_id, user (hashed), mood, action (like/love/skip), movie_id, position, room_id,   |
|                  | retriever, retriever_version, ranker, ranker_version, features (ranker inputs, optional) |
| ``session_end``  | session_id, user, mood, swipes, likes, duration_seconds, retriever, ranker               |
| ``room_completed`` | room_id, members, swipes, matches                                                      |

User ids are never logged: :func:`user_hash` gives a salted SHA-256 prefix (salt ``VIBESPACE_LOG_SALT``).
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Protocol

ACTIONS = ("like", "love", "skip")
POSITIVE = ("like", "love")
RELEVANCE = {"love": 2, "like": 1, "skip": 0}


class EventLogger(Protocol):
    """What the events need from the logger (``JsonLogger.emit``)."""

    def emit(self, severity: str, message: str, **fields: Any) -> Any:
        """Write one structured line."""
        ...


def user_hash(uid: str, salt: str | None = None) -> str:
    """Stable pseudonymous user id for logs (16 hex chars)."""
    salt = os.environ.get("VIBESPACE_LOG_SALT", "vibespace") if salt is None else salt
    return hashlib.sha256(f"{salt}:{uid}".encode()).hexdigest()[:16]


def swipe_event(
    *,
    session_id: str,
    uid: str,
    mood: str,
    action: str,
    movie_id: int,
    position: int,
    retriever: str,
    retriever_version: str | None,
    ranker: str,
    ranker_version: str | None,
    room_id: str | None = None,
    features: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Fields of one ``swipe`` line (raises ``ValueError`` on an unknown action)."""
    if action not in ACTIONS:
        raise ValueError(f"unknown swipe action '{action}'")
    fields: dict[str, Any] = {
        "event": "swipe",
        "session_id": session_id,
        "user": user_hash(uid),
        "mood": mood,
        "action": action,
        "liked": action in POSITIVE,
        "movie_id": int(movie_id),
        "position": int(position),
        "retriever": retriever,
        "retriever_version": retriever_version or "none",
        "ranker": ranker,
        "ranker_version": ranker_version or "none",
    }
    if room_id:
        fields["room_id"] = room_id
    if features:
        fields["features"] = {k: round(float(v), 6) for k, v in features.items()}
    return fields


def session_end_event(
    *,
    session_id: str,
    uid: str,
    mood: str,
    swipes: int,
    likes: int,
    duration_seconds: float,
    retriever: str,
    ranker: str,
) -> dict[str, Any]:
    """Fields of one ``session_end`` line."""
    return {
        "event": "session_end",
        "session_id": session_id,
        "user": user_hash(uid),
        "mood": mood,
        "swipes": int(swipes),
        "likes": int(likes),
        "duration_seconds": round(float(duration_seconds), 1),
        "retriever": retriever,
        "ranker": ranker,
    }


def room_completed_event(*, room_id: str, members: int, swipes: int, matches: int) -> dict[str, Any]:
    """Fields of one ``room_completed`` line."""
    return {"event": "room_completed", "room_id": room_id, "members": members, "swipes": swipes, "matches": matches}


def emit(log: EventLogger, fields: dict[str, Any]) -> None:
    """Write an event line at INFO."""
    log.emit("INFO", str(fields["event"]), **fields)
