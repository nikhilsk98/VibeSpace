"""Contract C4: the committed ``openapi.json`` matches the code, and the API honours it (schemathesis).

Every ``/v2`` operation of the committed document gets property-based requests (valid and invalid bodies,
parameters and headers, signed in as a fake Firebase user) against the app on fakes; each response must be
documented: status code, content type, headers and body schema. No 5xx is ever allowed.
"""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from typing import Any

import pytest
import schemathesis
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, settings
from schemathesis.core.parameters import ParameterLocation
from schemathesis.specs.openapi.checks import ignored_auth

from app.logging_utils import JsonLogger
from app.main import create_app
from app.v2.schemas import LANGUAGE_PATTERN
from scripts.export_openapi import DEFAULT_OUT, openapi_document, render
from tests.v2.conftest import make_services, v2_test_settings
from tests.v2.fakes import token

schema = schemathesis.openapi.from_path(str(DEFAULT_OUT)).include(path_regex=r"^/v2/")


def test_committed_openapi_is_up_to_date() -> None:
    """``Deployment/openapi.json`` is regenerated whenever the API changes (python scripts/export_openapi.py)."""
    assert DEFAULT_OUT.read_text(encoding="utf-8") == render(openapi_document())


def test_contract_shape() -> None:
    """The parts of C4 that clients rely on: bearer auth, the error model and the v2 operations."""
    spec: dict[str, Any] = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
    assert spec["info"]["version"] == "2.0.0" and spec["openapi"].startswith("3.")
    bearer = spec["components"]["securitySchemes"]["HTTPBearer"]
    assert bearer["type"] == "http" and bearer["scheme"] == "bearer" and "Firebase ID token" in bearer["description"]
    error = spec["components"]["schemas"]["ErrorResponse"]
    assert {"error"} <= set(error["required"])
    expected = {
        ("get", "/v2/health"),
        ("get", "/v2/moods"),
        ("get", "/v2/movies/{movie_id}"),
        ("post", "/v2/sessions"),
        ("get", "/v2/sessions/{session_id}/cards"),
        ("post", "/v2/sessions/{session_id}/swipes"),
        ("get", "/v2/me"),
        ("delete", "/v2/me"),
        ("get", "/v2/me/likes"),
        ("post", "/v2/rooms"),
        ("post", "/v2/rooms/{code}/join"),
        ("post", "/v2/rooms/{code}/swipes"),
        ("get", "/v2/rooms/{code}/results"),
    }
    actual = {(m, p) for p, ops in spec["paths"].items() if p.startswith("/v2/") for m in ops}
    assert actual == expected
    # the genre filter documents the ids it accepts (an unknown genre is a 422)
    genres = spec["components"]["schemas"]["Filters"]["properties"]["exclude_genres"]["items"]
    assert "drama" in genres["enum"] and "" not in genres["enum"]
    languages = spec["components"]["schemas"]["Filters"]["properties"]["languages"]["items"]
    assert languages["minLength"] == 2 and languages["pattern"] == LANGUAGE_PATTERN
    for method, path in expected - {("get", "/v2/health"), ("get", "/v2/moods"), ("get", "/v2/movies/{movie_id}")}:
        op = spec["paths"][path][method]
        assert op["security"] == [{"HTTPBearer": []}], (method, path)
        assert "401" in op["responses"] and "429" in op["responses"], (method, path)


@pytest.fixture(scope="module")
def contract_client() -> Iterator[TestClient]:
    """App on fakes with limits off (hypothesis sends hundreds of requests) and v1 disabled."""
    v2 = make_services(v2_test_settings(RATE_LIMITS_ENABLED="false"))
    app = create_app(log=JsonLogger(stream=io.StringIO()), v2_services=v2, v2_settings=v2.settings)
    app.state.v1_enabled = False
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _protected_operations() -> list[tuple[str, str]]:
    spec: dict[str, Any] = json.loads(DEFAULT_OUT.read_text(encoding="utf-8"))
    return sorted(
        (method, path)
        for path, ops in spec["paths"].items()
        for method, op in ops.items()
        if path.startswith("/v2/") and op.get("security") == [{"HTTPBearer": []}]
    )


@pytest.mark.parametrize(("method", "path"), _protected_operations())
def test_protected_operations_enforce_auth(contract_client: TestClient, method: str, path: str) -> None:
    """Every operation the document marks as signed-in only answers 401 without a valid token.

    (Replaces schemathesis' ``ignored_auth`` check, whose probes bypass the in-process client.)
    """
    url = path.replace("{session_id}", "00000000-0000-0000-0000-000000000000").replace("{code}", "ABC123")
    for headers in ({}, {"Authorization": "Bearer expired"}, {"Authorization": "Basic abc"}):
        res = contract_client.request(method.upper(), url, headers=headers, json={} if method == "post" else None)
        assert res.status_code == 401, (method, path, headers, res.text)
        assert res.headers["WWW-Authenticate"].startswith("Bearer")
        assert res.json()["error"]["code"] == "unauthenticated"


@schema.parametrize()
@settings(
    max_examples=100,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture, HealthCheck.too_slow, HealthCheck.filter_too_much],
)
def test_api_honours_contract(case: schemathesis.Case, contract_client: TestClient) -> None:
    """Responses to generated requests (signed in unless the case is about auth) conform to the committed document."""
    headers = dict(case.headers or {})
    about_headers = case.meta is not None and case.meta.is_negative_at(ParameterLocation.HEADER)
    if not about_headers and not any(k.lower() == "authorization" for k in headers):
        headers.update(token("contract-user", "Contract"))
    kwargs = case.as_transport_kwargs(base_url="http://testserver", headers=headers)
    response = contract_client.request(**{k: v for k, v in kwargs.items() if k != "files" or v})
    case.validate_response(response, headers=headers, excluded_checks=[ignored_auth])
