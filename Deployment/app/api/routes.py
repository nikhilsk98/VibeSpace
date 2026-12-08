"""``/api`` routes: thin handlers over :class:`~app.api.service.AppService`.

Authentication is optional on every route. Without a token the caller is a guest: the browser sends tonight's
session with each request and nothing is stored. With a valid Firebase ID token (``Authorization: Bearer ...``) the
caller is signed in: their history is excluded from the deck, their profile blends into the query, and the account
routes (``/api/me``, ``/api/saved``, ``/api/history``, ``/api/matches``, ``/api/swipes``, ``/api/seen``) work.
Errors use the ``/v2`` shape (``{"error": {code, message, details}, "request_id"}``).
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Request, Response, status
from fastapi.responses import HTMLResponse, JSONResponse
from slowapi import Limiter

from app.api import schemas
from app.api.config import ApiSettings
from app.api.party import add_party_routes
from app.api.service import AppService
from app.logging_utils import SIMULATION_HEADER
from app.v2.api import ERRORS, OPTIONAL_AUTH, PUBLIC_ERRORS, known_query_only, optional_user, services, verified_user
from app.v2.auth import AuthUser
from app.v2.db.repository import UserRecord
from app.v2.errors import ApiError
from app.v2.ratelimit import offloaded_limit, v2_limit
from app.v2.service import V2Services

IdOrSlug = Annotated[
    str, Path(min_length=1, max_length=220, pattern=r"^[A-Za-z0-9-]+$", description="Movie id, `<id>-<slug>` or slug")
]
HOT_READ_CACHE = "public, max-age=3600"  # moods, providers, landing posters: change only with a deploy or daily
ATTRIBUTION = {
    "tmdb": "This product uses the TMDB API but is not endorsed or certified by TMDB.",
    "justwatch": "Streaming availability data by JustWatch.",
}


def app_service(request: Request) -> AppService:
    """The running /api service (503 while starting or without a database)."""
    current: AppService | None = getattr(request.app.state, "api", None)
    if current is None or not current.started:
        raise ApiError(503, "unavailable", "the app API is starting or not enabled in this deployment")
    return current


Api = Annotated[AppService, Depends(app_service)]
Guest = Annotated[AuthUser | None, Depends(optional_user)]
Signed = Annotated[AuthUser, Depends(verified_user)]


async def account(request: Request, auth: AuthUser | None) -> UserRecord | None:
    """The ``users`` row of a signed-in caller, None for guests."""
    if auth is None:
        return None
    v2: V2Services = services(request)
    return await v2.account(auth)


def build_api_router(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    """All ``/api`` routes."""
    router = APIRouter(prefix="/api", dependencies=[Depends(known_query_only)])
    limit = offloaded_limit(limiter, v2_limit(settings.rate_limit_authenticated, settings.rate_limit_anonymous))
    event_limit = offloaded_limit(limiter, v2_limit(settings.rate_limit_events, settings.rate_limit_events))
    public: dict[str, Any] = {"responses": PUBLIC_ERRORS, "openapi_extra": OPTIONAL_AUTH}
    # public routes that take a JSON body can also answer 400 (a body that is not JSON)
    public_body: dict[str, Any] = {"responses": {**PUBLIC_ERRORS, 400: ERRORS[400]}, "openapi_extra": OPTIONAL_AUTH}

    # ------------------------------------------------------------------ public data
    @router.get(
        "/health",
        tags=["app"],
        response_model=schemas.ApiHealthOut,
        responses={503: {"model": schemas.ApiHealthOut, "description": "Degraded"}},
        summary="Readiness of the app API (catalog, deck, trailers, ratings)",
    )
    async def api_health(request: Request) -> JSONResponse:
        current: AppService | None = getattr(request.app.state, "api", None)
        if current is None or not current.started:
            return JSONResponse(
                {
                    "status": "degraded",
                    "catalog_size": 0,
                    "deck_movies": 0,
                    "playable_trailers": 0,
                    "details_version": None,
                    "mood_mapping": "none",
                    "retriever": [],
                    "ranker": "none",
                    "imdb_ratings": False,
                },
                status_code=503,
            )
        body = await current.health()
        return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)

    @router.get("/moods", tags=["app"], response_model=schemas.MoodsOut, summary="The 8 moods and 6 feelings", **public)
    @limit
    async def api_moods(request: Request, response: Response, api: Api, _auth: Guest) -> dict[str, Any]:
        response.headers["Cache-Control"] = HOT_READ_CACHE
        return api.moods.labels()

    @router.get(
        "/providers",
        tags=["app"],
        response_model=schemas.ProvidersListOut,
        summary="US subscription services a user can pick",
        **public,
    )
    @limit
    async def api_providers(request: Request, response: Response, api: Api, _auth: Guest) -> dict[str, Any]:
        response.headers["Cache-Control"] = HOT_READ_CACHE
        return api.provider_list()

    @router.get(
        "/landing/posters",
        tags=["app"],
        response_model=schemas.PostersOut,
        summary="Popular posters for the landing wall",
        **public,
    )
    @limit
    async def api_posters(request: Request, response: Response, api: Api, _auth: Guest) -> dict[str, Any]:
        response.headers["Cache-Control"] = HOT_READ_CACHE
        return {"posters": await api.landing_posters()}

    @router.get("/attribution", tags=["app"], response_model=schemas.AttributionOut, summary="Data credits")
    async def api_attribution(response: Response) -> dict[str, str]:
        response.headers["Cache-Control"] = "public, max-age=86400"
        return ATTRIBUTION

    @router.get(
        "/config", tags=["app"], response_model=schemas.ClientConfigOut, summary="Sign-in config for the browser"
    )
    async def api_config(response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "public, max-age=300"
        return {"firebase": settings.firebase_web, "auth_emulator_host": settings.auth_emulator_host}

    # ------------------------------------------------------------------ deck, match, details
    @router.post(
        "/recommendations",
        tags=["app"],
        response_model=schemas.RecommendationsOut,
        summary="Cards for tonight's session (never-ending deck)",
        **public_body,
    )
    @limit
    async def api_recommendations(
        request: Request, response: Response, api: Api, auth: Guest, body: schemas.RecommendationsRequest
    ) -> dict[str, Any]:
        return await api.recommendations(body, await account(request, auth))

    @router.post(
        "/match",
        tags=["app"],
        response_model=schemas.MatchOut,
        summary="Tonight's match and the runners-up",
        **public_body,
    )
    @limit
    async def api_match(
        request: Request, response: Response, api: Api, auth: Guest, body: schemas.SessionState
    ) -> dict[str, Any]:
        return await api.match(body, await account(request, auth))

    @router.post(
        "/movies/{id_or_slug}",
        tags=["app"],
        response_model=schemas.MovieDetailsOut,
        summary="Everything on the details page (the body is the session; empty = mood-free)",
        **public_body,
    )
    @limit
    async def api_movie(
        request: Request,
        response: Response,
        api: Api,
        auth: Guest,
        id_or_slug: IdOrSlug,
        body: schemas.OptionalSessionState | None = None,
    ) -> dict[str, Any]:
        st = body or schemas.OptionalSessionState()
        return await api.movie_details(id_or_slug, st, await account(request, auth))

    @router.post(
        "/movies/{id_or_slug}/similar",
        tags=["app"],
        response_model=schemas.SimilarOut,
        summary="More movies like this one for the session",
        **public_body,
    )
    @limit
    async def api_similar(
        request: Request,
        response: Response,
        api: Api,
        auth: Guest,
        id_or_slug: IdOrSlug,
        body: schemas.SessionState,
    ) -> dict[str, Any]:
        return await api.similar(id_or_slug, body, await account(request, auth))

    @router.post(
        "/share",
        tags=["app"],
        status_code=status.HTTP_201_CREATED,
        response_model=schemas.ShareOut,
        summary="A share link for a match",
        **public_body,
    )
    @limit
    async def api_share(
        request: Request, response: Response, api: Api, _auth: Guest, body: schemas.ShareIn
    ) -> dict[str, str]:
        return await api.share(body.movie_id, list(body.moods), body.match_percent, str(request.base_url))

    @router.post(
        "/events",
        tags=["app"],
        status_code=status.HTTP_204_NO_CONTENT,
        summary="One swipe for monitoring (logged, never stored)",
        **public_body,
    )
    @event_limit
    async def api_event(request: Request, response: Response, api: Api, auth: Guest, body: schemas.EventIn) -> Response:
        api.event(body, auth, request.headers.get(SIMULATION_HEADER))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ------------------------------------------------------------------ signed-in
    async def user_of(request: Request, auth: AuthUser) -> UserRecord:
        return await services(request).account(auth)

    @router.get(
        "/me",
        tags=["account"],
        response_model=schemas.MeOut,
        responses=ERRORS,
        summary="The signed-in user's account and settings",
    )
    @limit
    async def api_me(request: Request, response: Response, api: Api, auth: Signed) -> dict[str, Any]:
        return await api.me(await user_of(request, auth), auth)

    @router.put(
        "/me",
        tags=["account"],
        response_model=schemas.MeOut,
        responses=ERRORS,
        summary="Change settings (omitted fields stay)",
    )
    @limit
    async def api_put_me(
        request: Request, response: Response, api: Api, auth: Signed, body: schemas.MeIn
    ) -> dict[str, Any]:
        return await api.update_me(await user_of(request, auth), auth, body.model_dump(exclude_unset=True))

    @router.delete(
        "/me",
        tags=["account"],
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERRORS,
        summary="Delete the account and everything stored about it",
    )
    @limit
    async def api_delete_me(request: Request, response: Response, api: Api, auth: Signed) -> Response:
        await api.delete_me(await user_of(request, auth))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.delete(
        "/me/taste",
        tags=["account"],
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERRORS,
        summary="Reset the taste profile and seen answers",
    )
    @limit
    async def api_reset_taste(request: Request, response: Response, api: Api, auth: Signed) -> Response:
        await api.reset_taste(await user_of(request, auth))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.get(
        "/saved",
        tags=["account"],
        response_model=schemas.SavedListOut,
        responses=ERRORS,
        summary="Saved movies (super likes and manual saves), newest first",
    )
    @limit
    async def api_saved(request: Request, response: Response, api: Api, auth: Signed) -> dict[str, Any]:
        return await api.saved(await user_of(request, auth))

    @router.post(
        "/saved",
        tags=["account"],
        status_code=status.HTTP_201_CREATED,
        response_model=schemas.SavedOut,
        responses=ERRORS,
        summary="Save a movie",
    )
    @limit
    async def api_add_saved(
        request: Request, response: Response, api: Api, auth: Signed, body: schemas.SavedIn
    ) -> dict[str, Any]:
        return await api.add_saved(await user_of(request, auth), body.movie_id)

    @router.delete(
        "/saved/{movie_id}",
        tags=["account"],
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERRORS,
        summary="Unsave a movie",
    )
    @limit
    async def api_remove_saved(
        request: Request,
        response: Response,
        api: Api,
        auth: Signed,
        movie_id: Annotated[int, Path(gt=0, le=2_147_483_647)],
    ) -> Response:
        user = await user_of(request, auth)
        if not await api.repo.remove_saved(user.id, movie_id):
            raise ApiError(404, "not_found", "movie is not saved")
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.get(
        "/history",
        tags=["account"],
        response_model=schemas.HistoryOut,
        responses=ERRORS,
        summary="Past matches, newest first",
    )
    @limit
    async def api_history(request: Request, response: Response, api: Api, auth: Signed) -> dict[str, Any]:
        return await api.history(await user_of(request, auth))

    @router.post(
        "/matches",
        tags=["account"],
        status_code=status.HTTP_201_CREATED,
        response_model=schemas.MatchRecordOut,
        responses=ERRORS,
        summary="Keep tonight's match",
    )
    @limit
    async def api_add_match(
        request: Request, response: Response, api: Api, auth: Signed, body: schemas.MatchIn
    ) -> dict[str, Any]:
        return await api.add_match(await user_of(request, auth), body)

    @router.post(
        "/swipes",
        tags=["account"],
        response_model=schemas.SwipeBatchOut,
        responses=ERRORS,
        summary="Store swipes (also the one-time sync of a guest night after sign-in)",
    )
    @limit
    async def api_swipes(
        request: Request, response: Response, api: Api, auth: Signed, body: schemas.SwipeBatchIn
    ) -> dict[str, Any]:
        return await api.store_swipes(await user_of(request, auth), body)

    @router.delete(
        "/swipes/tonight",
        tags=["account"],
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERRORS,
        summary="Forget tonight's swipes (the profile is rebuilt without them)",
    )
    @limit
    async def api_clear_tonight(request: Request, response: Response, api: Api, auth: Signed) -> Response:
        await api.clear_tonight(await user_of(request, auth))
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    @router.post(
        "/seen",
        tags=["account"],
        status_code=status.HTTP_204_NO_CONTENT,
        responses=ERRORS,
        summary="Mark a movie as seen (with an optional answer)",
    )
    @limit
    async def api_seen(request: Request, response: Response, api: Api, auth: Signed, body: schemas.SeenIn) -> Response:
        await api.put_seen(await user_of(request, auth), body.movie_id, body.rating)
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    # ------------------------------------------------------------------ watch party (app/api/party.py)
    add_party_routes(router, limit, event_limit, public_body)

    return router


def build_share_router(limiter: Limiter, settings: ApiSettings) -> APIRouter:
    """``GET /s/{token}``: the Open Graph page behind a share link."""
    router = APIRouter()
    limit = offloaded_limit(limiter, v2_limit(settings.rate_limit_anonymous, settings.rate_limit_anonymous))

    @router.get("/s/{token}", include_in_schema=False, response_class=HTMLResponse)
    @limit
    async def share_page(
        request: Request,
        response: Response,
        api: Api,
        token: Annotated[str, Path(min_length=4, max_length=24, pattern=r"^[A-Za-z0-9_-]+$")],
    ) -> HTMLResponse:
        page = await api.share_page(token, str(request.base_url))
        return HTMLResponse(page, headers={"Cache-Control": "public, max-age=300"})

    return router
