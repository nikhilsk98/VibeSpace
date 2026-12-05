"""``/v2`` routes (contract C4): thin handlers over :class:`~app.v2.service.V2Services`.

Authentication: ``Authorization: Bearer <Firebase ID token>`` on every route except ``GET /v2/health``,
``GET /v2/moods`` and ``GET /v2/movies/{movie_id}`` (public; a token there is optional and only raises the rate
limit). Errors use the shape in :mod:`app.v2.errors`. Rate limits: 60 requests / minute per signed-in user and
20 / minute per IP without a token (``X-RateLimit-*`` headers on every limited response, ``Retry-After`` on 429).
Unknown query parameters are rejected (422), so a misspelt one never passes silently.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Path, Query, Request, Response, status
from fastapi.dependencies.models import Dependant
from fastapi.responses import JSONResponse
from fastapi.routing import APIRoute
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from slowapi import Limiter

from app import schemas as v1_schemas
from app.v2 import schemas
from app.v2.auth import AuthUser, bearer_token
from app.v2.config import V2Settings
from app.v2.db.repository import UserRecord
from app.v2.errors import ApiError
from app.v2.ratelimit import offloaded_limit, v2_limit
from app.v2.service import V2Services

BEARER = HTTPBearer(auto_error=False, description="Firebase ID token of the signed-in user")
ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": schemas.ErrorResponse, "description": text}
    for code, text in {
        400: "Malformed request body (not valid JSON)",
        401: "Missing, invalid or expired Firebase ID token",
        403: "Not allowed (for example: not a member of the room)",
        404: "Not found",
        409: "Conflict (already swiped differently, room full or closed)",
        422: "Invalid input",
        429: "Rate limit exceeded (see Retry-After)",
        503: "API v2 unavailable (database not configured or not ready)",
    }.items()
}
PUBLIC_ERRORS: dict[int | str, dict[str, Any]] = {
    k: v for k, v in ERRORS.items() if k in (404, 422, 429, 503)
}  # no body, so no 400
PUBLIC_ERRORS[401] = {"model": schemas.ErrorResponse, "description": "Invalid or expired token (the token is optional)"}
# Public routes: the token is optional (signed-in callers get the per-user rate limit). FastAPI appends this to the
# operation's security list, so the document reads "HTTPBearer, or nothing".
OPTIONAL_AUTH: dict[str, Any] = {"security": [{}]}

SessionId = Annotated[str, Path(description="Session id returned by POST /v2/sessions")]
RoomCode = Annotated[str, Path(description="Room code (6 characters, case-insensitive)", max_length=16)]
CardCount = Annotated[int | None, Query(ge=1, le=30, description="Number of cards (default 10)")]


def services(request: Request) -> V2Services:
    """The running v2 services (503 while starting or when ``DATABASE_URL`` is not set)."""
    current: V2Services | None = getattr(request.app.state, "v2", None)
    if current is None:
        settings: V2Settings | None = getattr(request.app.state, "v2_settings", None)
        if settings is None or not settings.configured:
            raise ApiError(503, "unavailable", "API v2 is not enabled in this deployment (DATABASE_URL is not set)")
        raise ApiError(503, "unavailable", "API v2 is starting; try again in a few seconds")
    return current


Services = Annotated[V2Services, Depends(services)]


async def verified_user(
    request: Request,
    svc: Services,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER)],
) -> AuthUser:
    """The caller's verified Firebase identity (401 without a valid token)."""
    header = f"{credentials.scheme} {credentials.credentials}" if credentials else request.headers.get("authorization")
    user = await svc.verifier.verify(bearer_token(header))
    svc.check_sign_in(user)
    request.state.rate_key = f"user:{user.uid}"
    return user


async def current_user(svc: Services, user: Annotated[AuthUser, Depends(verified_user)]) -> UserRecord:
    """The caller's ``users`` row (created on the first authenticated call)."""
    return await svc.account(user)


async def optional_user(
    request: Request,
    svc: Services,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(BEARER)],
) -> AuthUser | None:
    """Verified identity when a token is sent (public routes); None otherwise."""
    if credentials is None and not request.headers.get("authorization"):
        return None
    return await verified_user(request, svc, credentials)


User = Annotated[UserRecord, Depends(current_user)]


def _declared_query(dependant: Dependant) -> set[str]:
    names = {param.alias for param in dependant.query_params}
    for sub in dependant.dependencies:
        names |= _declared_query(sub)
    return names


async def known_query_only(request: Request) -> None:
    """422 when the query string has a parameter the operation does not declare."""
    route = request.scope.get("route")
    if not isinstance(route, APIRoute) or not request.query_params:
        return
    unknown = sorted(set(request.query_params) - _declared_query(route.dependant))
    if unknown:
        details = [{"loc": ["query", name], "msg": "unknown query parameter"} for name in unknown]
        raise ApiError(422, "validation_error", "invalid request", details)


def _with_id(request: Request, body: dict[str, Any]) -> dict[str, Any]:
    body["request_id"] = getattr(request.state, "request_id", None)
    return body


def build_router(limiter: Limiter, settings: V2Settings) -> APIRouter:
    """All ``/v2`` routes, rate limited by ``limiter`` (the instance stored in ``app.state.limiter``)."""
    router = APIRouter(prefix="/v2", dependencies=[Depends(known_query_only)])
    limit = offloaded_limit(limiter, v2_limit(settings.rate_limit_authenticated, settings.rate_limit_anonymous))

    # ------------------------------------------------------------------ health and public data
    @router.get(
        "/health",
        tags=["health"],
        response_model=schemas.V2HealthResponse,
        responses={503: {"model": schemas.V2HealthResponse, "description": "Degraded or disabled"}},
        summary="Readiness of API v2 (database, Redis, catalog, plugins)",
    )
    async def v2_health(request: Request) -> JSONResponse:
        current: V2Services | None = getattr(request.app.state, "v2", None)
        if current is None:
            configured = settings.configured
            body: dict[str, Any] = {
                "status": "degraded" if configured else "disabled",
                "environment": settings.environment,
                "database": {"status": "error" if configured else "disabled", "error": "not started"},
                "redis": {"status": "disabled"},
                "catalog_version": "none",
                "catalog_size": 0,
                "recommendable": 0,
                "retriever": [],
                "ranker": "none",
                "plugins": {},
            }
            return JSONResponse(body, status_code=503)
        body = await current.health()
        return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)

    @router.get(
        "/moods",
        tags=["catalog"],
        response_model=v1_schemas.MoodsResponse,
        responses=PUBLIC_ERRORS,
        summary="Target moods and current moods (public)",
        openapi_extra=OPTIONAL_AUTH,
    )
    @limit
    async def v2_moods(
        request: Request, response: Response, svc: Services, _user: Annotated[AuthUser | None, Depends(optional_user)]
    ) -> dict[str, Any]:
        return svc.moods()

    @router.get(
        "/movies/{movie_id}",
        tags=["catalog"],
        response_model=schemas.MovieResponse,
        responses=PUBLIC_ERRORS,
        summary="One movie with its Movie DNA (public)",
        openapi_extra=OPTIONAL_AUTH,
    )
    @limit
    async def get_movie(
        request: Request,
        response: Response,
        svc: Services,
        _user: Annotated[AuthUser | None, Depends(optional_user)],
        movie_id: Annotated[int, Path(gt=0, le=2_147_483_647)],
    ) -> dict[str, Any]:
        return _with_id(request, await svc.movie(movie_id))

    # ------------------------------------------------------------------ solo sessions
    @router.post(
        "/sessions",
        tags=["sessions"],
        status_code=status.HTTP_201_CREATED,
        response_model=schemas.SessionResponse,
        responses=ERRORS,
        summary="Start a solo session and get the first cards",
    )
    @limit
    async def create_session(
        request: Request, response: Response, svc: Services, user: User, body: schemas.SessionCreate
    ) -> dict[str, Any]:
        out = await svc.start_session(user, body.mood, body.current_mood, body.filters.model_dump(), body.k)
        return _with_id(request, out)

    @router.get(
        "/sessions/{session_id}/cards",
        tags=["sessions"],
        response_model=schemas.CardsResponse,
        responses=ERRORS,
        summary="Next cards of a session (no swipe)",
    )
    @limit
    async def session_cards(
        request: Request, response: Response, svc: Services, user: User, session_id: SessionId, k: CardCount = None
    ) -> dict[str, Any]:
        return _with_id(request, await svc.cards(user, session_id, k))

    @router.post(
        "/sessions/{session_id}/swipes",
        tags=["sessions"],
        response_model=schemas.SwipeResponse,
        responses=ERRORS,
        summary="Swipe a card (like, love or skip) and get the next cards",
        description=(
            "Updates the session vector (like: s + 0.3 (m - s), love: 0.5, skip: s - 0.15 (m - s), clipped to "
            "[0, 1]) and, on like / love, the long-term profile. Retrying the same swipe is safe (replayed = true); "
            "a different action on an already swiped movie is a 409."
        ),
    )
    @limit
    async def swipe(
        request: Request,
        response: Response,
        svc: Services,
        user: User,
        session_id: SessionId,
        body: schemas.SwipeCreate,
    ) -> dict[str, Any]:
        return _with_id(request, await svc.swipe(user, session_id, body.movie_id, body.action, body.k))

    # ------------------------------------------------------------------ the signed-in user
    @router.get("/me", tags=["me"], response_model=schemas.MeResponse, responses=ERRORS, summary="Profile and counts")
    @limit
    async def me(request: Request, response: Response, svc: Services, user: User) -> dict[str, Any]:
        return _with_id(request, await svc.me(user))

    @router.get(
        "/me/likes",
        tags=["me"],
        response_model=schemas.LikesResponse,
        responses=ERRORS,
        summary="Liked and loved movies, newest first (paginated)",
    )
    @limit
    async def likes(
        request: Request,
        response: Response,
        svc: Services,
        user: User,
        page_size: Annotated[int, Query(ge=1, le=100)] = 20,
        page_token: Annotated[str | None, Query(max_length=64)] = None,
    ) -> dict[str, Any]:
        return _with_id(request, await svc.likes(user, page_size, page_token))

    @router.delete(
        "/me",
        tags=["me"],
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERRORS,
        summary="Delete all of the user's VibeSpace data (profile, sessions, swipes, room memberships)",
        description="The Firebase account itself is deleted by the app (Firebase SDK); a later call starts afresh.",
    )
    @limit
    async def delete_me(request: Request, response: Response, svc: Services, user: User) -> Response:
        await svc.delete_me(user)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ------------------------------------------------------------------ group rooms
    @router.post(
        "/rooms",
        tags=["rooms"],
        status_code=status.HTTP_201_CREATED,
        response_model=schemas.RoomResponse,
        responses=ERRORS,
        summary="Open a group room (you are its first member)",
    )
    @limit
    async def create_room(
        request: Request, response: Response, svc: Services, user: User, body: schemas.RoomCreate
    ) -> dict[str, Any]:
        out = await svc.create_room(user, body.mood, body.current_mood, body.filters.model_dump(), body.k)
        return _with_id(request, out)

    @router.post(
        "/rooms/{code}/join",
        tags=["rooms"],
        response_model=schemas.RoomResponse,
        responses=ERRORS,
        summary="Join a room (idempotent) and get your cards",
    )
    @limit
    async def join_room(
        request: Request,
        response: Response,
        svc: Services,
        user: User,
        code: RoomCode,
        body: Annotated[schemas.RoomJoin | None, Body()] = None,
    ) -> dict[str, Any]:
        return _with_id(request, await svc.join_room(user, code, body.k if body else None))

    @router.post(
        "/rooms/{code}/swipes",
        tags=["rooms"],
        response_model=schemas.RoomSwipeResponse,
        responses=ERRORS,
        summary="Swipe in a room and get your next cards (room swipes do not change your long-term profile)",
    )
    @limit
    async def room_swipe(
        request: Request, response: Response, svc: Services, user: User, code: RoomCode, body: schemas.SwipeCreate
    ) -> dict[str, Any]:
        return _with_id(request, await svc.room_swipe(user, code, body.movie_id, body.action, body.k))

    @router.get(
        "/rooms/{code}/results",
        tags=["rooms"],
        response_model=schemas.RoomResultsResponse,
        responses=ERRORS,
        summary="Group results ranked by fairness score, with each member's match",
        description="fairness = mean member match - 0.5 * max(0, 0.5 - min member match).",
    )
    @limit
    async def room_results(
        request: Request, response: Response, svc: Services, user: User, code: RoomCode
    ) -> dict[str, Any]:
        return _with_id(request, await svc.room_results(user, code))

    return router
