"""Build ``Frontend/contract/openapi.json``: the v1 API of ``Deployment/app`` plus the v2 draft from contract C4.

The frontend's typed client is generated from ``Deployment/openapi.json`` (contract C4, committed by the backend
part). Until that file exists, this draft stands in for it: v1 paths come from the real FastAPI app, and the v2
paths (sessions, swipes, cards, me, likes, rooms, movies) follow C4 in the project handoff document.

Run with the Deployment environment from the repository root:
    Deployment/.venv/bin/python Frontend/contract/build_contract.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "openapi.json"
sys.path.insert(0, str(ROOT / "Deployment"))

from app.main import create_app  # noqa: E402
from app.schemas import DnaScores, Reason  # noqa: E402

Action = Literal["like", "love", "skip"]


class Filters(BaseModel):
    """Hard filters applied to every card of a session or room."""

    languages: list[str] = Field(default_factory=list, description="ISO 639-1 codes")
    max_runtime: float | None = Field(default=None, gt=0, le=1000, description="Minutes")
    exclude_genres: list[str] = Field(default_factory=list)


class Card(BaseModel):
    """One movie card of the swipe deck."""

    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    runtime: float | None
    language: str | None
    poster_url: str | None
    trailer_url: str | None
    match_score: float = Field(description="1 - weighted DNA distance to the target, in [0, 1]")
    why: list[Reason] = Field(description="Top 3 matching dimensions")
    dna: DnaScores


class ModelVersions(BaseModel):
    """Versions of the models that produced a response."""

    movie_dna: str
    retriever: str = Field(description="two_tower:<version> or dna")
    ranker: str = Field(description="lightgbm:<version> or score")


class SessionCreate(BaseModel):
    """Input of ``POST /v2/sessions``."""

    mood: str = Field(min_length=1, max_length=40)
    current_mood: str | None = Field(default=None, max_length=40)
    filters: Filters = Field(default_factory=Filters)
    k: int = Field(default=10, ge=1, le=30)


class Session(BaseModel):
    """A swipe session and its first cards."""

    session_id: str
    mood: str
    current_mood: str | None
    cards: list[Card]
    session_dna: DnaScores
    n_swipes: int
    model_versions: ModelVersions


class SwipeCreate(BaseModel):
    """Input of ``POST /v2/sessions/{session_id}/swipes`` and ``POST /v2/rooms/{room_id}/swipes``."""

    movie_id: int
    action: Action


class SwipeResult(BaseModel):
    """The next cards after a swipe (the session vector moves towards liked movies)."""

    session_id: str
    next_cards: list[Card]
    session_dna: DnaScores
    n_swipes: int


class CardsResponse(BaseModel):
    """Output of ``GET /v2/sessions/{session_id}/cards`` and ``GET /v2/rooms/{room_id}/cards``."""

    cards: list[Card]


class Me(BaseModel):
    """The signed-in user's profile."""

    uid: str
    display_name: str | None
    email: str | None
    n_likes: int
    n_sessions: int
    profile_dna: DnaScores | None = Field(description="Running mean of liked movies' DNA; null before any like")


class Like(BaseModel):
    """A liked or loved movie."""

    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    poster_url: str | None
    action: Literal["like", "love"]
    liked_at: str = Field(description="ISO 8601 date-time")
    dna: DnaScores


class LikesResponse(BaseModel):
    """Output of ``GET /v2/me/likes``."""

    likes: list[Like]


class Deleted(BaseModel):
    """Output of ``DELETE /v2/me``."""

    deleted: bool


class RoomCreate(BaseModel):
    """Input of ``POST /v2/rooms``."""

    mood: str = Field(min_length=1, max_length=40)
    current_mood: str | None = None
    filters: Filters = Field(default_factory=Filters)


class RoomJoin(BaseModel):
    """Input of ``POST /v2/rooms/join``."""

    code: str = Field(min_length=4, max_length=12)


class Member(BaseModel):
    """One member of a group room."""

    uid: str
    display_name: str | None
    n_swipes: int


class Room(BaseModel):
    """A group room."""

    room_id: str
    code: str
    mood: str
    host_uid: str
    members: list[Member]
    status: Literal["open", "closed"]


class RoomResult(BaseModel):
    """One movie of the room results, with each member's match and the fairness score."""

    movie: Card
    member_matches: dict[str, float] = Field(description="uid -> match in [0, 1]")
    fairness: float = Field(description="mean member match - 0.5 * max(0, 0.5 - min member match)")


class RoomResults(BaseModel):
    """Output of ``GET /v2/rooms/{room_id}/results``."""

    room_id: str
    results: list[RoomResult]
    n_members: int


def v2_app() -> FastAPI:
    """FastAPI app with the v2 draft endpoints (signatures only, used to render the OpenAPI document)."""
    app = FastAPI()
    auth = Header(description="Bearer <Firebase ID token>")
    notimpl = NotImplementedError("contract only")

    @app.post("/v2/sessions", response_model=Session, tags=["sessions"])
    def create_session(body: SessionCreate, authorization: str = auth) -> Session:
        raise notimpl

    @app.get("/v2/sessions/{session_id}/cards", response_model=CardsResponse, tags=["sessions"])
    def session_cards(session_id: str, authorization: str = auth) -> CardsResponse:
        raise notimpl

    @app.post("/v2/sessions/{session_id}/swipes", response_model=SwipeResult, tags=["sessions"])
    def swipe(session_id: str, body: SwipeCreate, authorization: str = auth) -> SwipeResult:
        raise notimpl

    @app.get("/v2/me", response_model=Me, tags=["me"])
    def me(authorization: str = auth) -> Me:
        raise notimpl

    @app.delete("/v2/me", response_model=Deleted, tags=["me"])
    def delete_me(authorization: str = auth) -> Deleted:
        raise notimpl

    @app.get("/v2/me/likes", response_model=LikesResponse, tags=["me"])
    def likes(authorization: str = auth) -> LikesResponse:
        raise notimpl

    @app.post("/v2/rooms", response_model=Room, tags=["rooms"])
    def create_room(body: RoomCreate, authorization: str = auth) -> Room:
        raise notimpl

    @app.post("/v2/rooms/join", response_model=Room, tags=["rooms"])
    def join_room(body: RoomJoin, authorization: str = auth) -> Room:
        raise notimpl

    @app.get("/v2/rooms/{room_id}", response_model=Room, tags=["rooms"])
    def get_room(room_id: str, authorization: str = auth) -> Room:
        raise notimpl

    @app.get("/v2/rooms/{room_id}/cards", response_model=CardsResponse, tags=["rooms"])
    def room_cards(room_id: str, authorization: str = auth) -> CardsResponse:
        raise notimpl

    @app.post("/v2/rooms/{room_id}/swipes", response_model=SwipeResult, tags=["rooms"])
    def room_swipe(room_id: str, body: SwipeCreate, authorization: str = auth) -> SwipeResult:
        raise notimpl

    @app.get("/v2/rooms/{room_id}/results", response_model=RoomResults, tags=["rooms"])
    def room_results(room_id: str, authorization: str = auth) -> RoomResults:
        raise notimpl

    @app.get("/v2/movies/{movie_id}", response_model=Card, tags=["movies"])
    def movie(movie_id: int) -> Card:
        raise notimpl

    return app


def build() -> dict:
    """Merge the v1 document of the real app with the v2 draft."""
    v1 = create_app().openapi()
    v2 = v2_app().openapi()
    doc = dict(v1)
    doc["info"] = {
        "title": "VibeSpace API",
        "version": "2.0.0-draft",
        "description": "v1 endpoints from Deployment/app plus the v2 draft of contract C4. "
        "Replaced by Deployment/openapi.json once the backend commits it.",
    }
    doc["paths"] = {**v1["paths"], **v2["paths"]}
    schemas = {**v1.get("components", {}).get("schemas", {}), **v2.get("components", {}).get("schemas", {})}
    doc["components"] = {"schemas": dict(sorted(schemas.items()))}
    return doc


def mock_moods() -> dict:
    """``GET /moods`` payload for the mock API, read from the real mood mapping (targets and weights included)."""
    import yaml

    raw = yaml.safe_load((ROOT / "Deployment/configs/mood_mapping_v1.yaml").read_text(encoding="utf-8"))
    moods = [
        {
            "id": key,
            "name": m["name"],
            "emoji": m["emoji"],
            "description": m["description"],
            "examples": [e["title"] for e in m["examples"]],
            "top_dimensions": m["top_dimensions"][:3],
            "target": m["target"],
            "weights": m["weights"],
        }
        for key, m in raw["moods"].items()
    ]
    current = [{"id": k, "name": v["name"], "limits": v["limits"]} for k, v in raw["current_moods"].items()]
    return {"version": raw["version"], "moods": moods, "current_moods": current}


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=2, sort_keys=False) + "\n", encoding="utf-8")
    moods_out = OUT.parent.parent / "mock-api" / "moods.json"
    moods_out.parent.mkdir(exist_ok=True)
    moods_out.write_text(json.dumps(mock_moods(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} and {moods_out.relative_to(ROOT)}")
