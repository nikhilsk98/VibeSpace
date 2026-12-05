"""Locust load test of the VibeSpace API: the traffic mix of a swiping user.

Run (from ``Deployment/``, after ``pip install -r requirements-loadtest.txt``)::

    locust -f loadtest/locustfile.py --headless -u 50 -r 5 -t 10m \
        --host https://vibespace-api-jx7ktsdmqa-ue.a.run.app --csv build/loadtest/run
    python -m loadtest.check_results build/loadtest/run_stats.csv

Every request carries ``X-VibeSpace-Simulation: load-test`` so drift and recommender monitoring ignore it.
With ``VIBESPACE_ID_TOKEN`` (a Firebase ID token) set, users also run the v2 flow: create a session, fetch cards,
swipe, read likes (contract C4); without it only the v1 endpoints are exercised.
"""

from __future__ import annotations

import os
import random
from typing import Any

from locust import HttpUser, between, task

MOODS = ["beast_mode", "feel_good", "cozy", "mind_bending", "heartbreak", "edge_of_seat", "laugh_out_loud"]
PLOT = (
    "A retired hitman is pulled back into the criminal underworld when gangsters kill the dog his late wife left him."
)
HEADERS = {"X-VibeSpace-Simulation": "load-test"}


class SwipingUser(HttpUser):
    """Browses moods, asks for recommendations, predicts DNA; v2 sessions when a token is given."""

    wait_time = between(1, 3)

    def on_start(self) -> None:
        """Optional v2 auth header."""
        token = os.environ.get("VIBESPACE_ID_TOKEN", "")
        self.v2 = bool(token)
        self.headers: dict[str, str] = {**HEADERS, **({"Authorization": f"Bearer {token}"} if token else {})}
        self.session_id: str | None = None

    @task(1)
    def moods(self) -> None:
        """GET /moods."""
        self.client.get("/moods", headers=self.headers, name="/moods")

    @task(5)
    def recommend(self) -> None:
        """POST /recommend with a random mood."""
        body: dict[str, Any] = {"mood": random.choice(MOODS), "k": 10}  # noqa: S311 - load mix, not security
        self.client.post("/recommend", json=body, headers=self.headers, name="/recommend")

    @task(2)
    def predict(self) -> None:
        """POST /predict for one plot."""
        body = {"title": "Load test", "overview": PLOT, "genres": ["action"], "runtime": 101, "release_year": 2014}
        self.client.post("/predict", json=body, headers=self.headers, name="/predict")

    @task(1)
    def health(self) -> None:
        """GET /health."""
        self.client.get("/health", headers=self.headers, name="/health")

    @task(4)
    def v2_session(self) -> None:
        """v2: session -> cards -> a few swipes (only with VIBESPACE_ID_TOKEN)."""
        if not self.v2:
            return
        if self.session_id is None:
            res = self.client.post(
                "/v2/sessions",
                json={"mood": random.choice(MOODS)},  # noqa: S311 - load mix, not security
                headers=self.headers,
                name="/v2/sessions",
            )
            self.session_id = res.json().get("session_id") if res.ok else None
            return
        cards = self.client.get(
            f"/v2/sessions/{self.session_id}/cards", headers=self.headers, name="/v2/sessions/:id/cards"
        )
        items = cards.json().get("cards", []) if cards.ok else []
        for card in items[:3]:
            action = random.choice(["like", "love", "skip"])  # noqa: S311
            self.client.post(
                f"/v2/sessions/{self.session_id}/swipes",
                json={"movie_id": card.get("movie_id"), "action": action},
                headers=self.headers,
                name="/v2/sessions/:id/swipes",
            )
