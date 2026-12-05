"""One error shape for every ``/v2`` response that is not a success.

    {"error": {"code": "not_found", "message": "session not found", "details": null}, "request_id": "..."}

``code`` is stable and machine-readable; ``message`` is for people. v1 endpoints keep their original
``{"detail": ..., "request_id": ...}`` shape.
"""

from __future__ import annotations

from typing import Any

from fastapi import Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

CODES = {
    400: "bad_request",
    401: "unauthenticated",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    422: "validation_error",
    429: "rate_limited",
    500: "internal",
    503: "unavailable",
}


class ApiError(Exception):
    """An expected error with a status, a stable code and a readable message."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers or {}


def not_found(what: str) -> ApiError:
    """404 for a missing resource."""
    return ApiError(404, "not_found", f"{what} not found")


def is_v2(request: Request) -> bool:
    """True for paths that answer errors in the v2 shape: ``/v2``, the app's ``/api`` and share pages ``/s/``."""
    path = request.url.path
    return path.startswith(("/v2", "/s/")) or path == "/api" or path.startswith("/api/")


def error_response(
    request: Request,
    status: int,
    code: str,
    message: str,
    details: Any = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """The v2 error body."""
    body = {
        "error": {"code": code, "message": message, "details": jsonable_encoder(details)},
        "request_id": getattr(request.state, "request_id", None),
    }
    return JSONResponse(body, status_code=status, headers=headers)
