"""Locust load test of API v2 on staging (``make load-test``; never point it at production).

Each simulated user is a real Firebase test user (``loadtest-*``, created and deleted by ``deploy/staging.py``;
their ID tokens are read from ``LOADTEST_USERS_FILE``). A user starts a swipe session and mostly swipes, with
occasional card refreshes, profile and likes reads, catalog reads, new sessions and a one-member room. Think time
is 1-3 s, so one user stays near 30 requests / minute, under the per-user limit of 60 / minute: a 429 here is a
real failure. Requests are grouped by route template in the statistics.
"""

from __future__ import annotations

import itertools
import json
import os
import random
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task
from locust.env import Environment

USERS: list[dict[str, str]] = []
NEXT_USER = itertools.count()
MOODS: list[str] = ["cozy", "feel_good", "beast_mode"]
ACTIONS = ("like", "love", "skip")
ACTION_WEIGHTS = (0.4, 0.15, 0.45)


@events.init.add_listener
def load_users(environment: Environment, **_: Any) -> None:
    """Read the test users' tokens once per process."""
    path = os.environ.get("LOADTEST_USERS_FILE")
    if not path:
        raise RuntimeError("set LOADTEST_USERS_FILE (deploy/staging.py users create ... --file <path>)")
    USERS.extend(json.loads(Path(path).read_text(encoding="utf-8")))


class SwipingUser(HttpUser):
    """A signed-in user swiping through a mood session."""

    wait_time = between(1, 3)

    def on_start(self) -> None:
        """Take the next test user and start a session."""
        user = USERS[next(NEXT_USER) % len(USERS)]
        self.client.headers["Authorization"] = f"Bearer {user['id_token']}"
        self.session_id = ""
        self.cards: list[int] = []
        self.seen: list[int] = []
        moods = self.client.get("/v2/moods", name="/v2/moods")
        if moods.ok:
            MOODS[:] = [m["id"] for m in moods.json()["moods"]] or MOODS
        self.new_session()

    def _take(self, body: dict[str, Any]) -> None:
        self.cards = [c["movie_id"] for c in body.get("cards", [])]

    @task(1)
    def new_session(self) -> None:
        """Start a new session with a random mood."""
        with self.client.post(
            "/v2/sessions", json={"mood": random.choice(MOODS), "k": 10}, name="/v2/sessions", catch_response=True
        ) as res:
            if res.status_code != 201:
                res.failure(f"HTTP {res.status_code}")
                return
            body = res.json()
            self.session_id = body["session_id"]
            self._take(body)

    @task(8)
    def swipe(self) -> None:
        """Swipe on the next card (like / love / skip)."""
        if not self.session_id:
            self.new_session()
            return
        if not self.cards:
            self.refresh()
            return
        movie = self.cards.pop(0)
        action = random.choices(ACTIONS, ACTION_WEIGHTS)[0]
        with self.client.post(
            f"/v2/sessions/{self.session_id}/swipes",
            json={"movie_id": movie, "action": action, "k": 10},
            name="/v2/sessions/{id}/swipes",
            catch_response=True,
        ) as res:
            if res.status_code != 200:
                res.failure(f"HTTP {res.status_code}")
                return
            self.seen.append(movie)
            self._take(res.json())

    @task(2)
    def refresh(self) -> None:
        """Fetch fresh cards for the current session."""
        if not self.session_id:
            return
        res = self.client.get(f"/v2/sessions/{self.session_id}/cards?k=10", name="/v2/sessions/{id}/cards")
        if res.ok:
            self._take(res.json())

    @task(1)
    def me(self) -> None:
        """Profile and counts."""
        self.client.get("/v2/me", name="/v2/me")

    @task(1)
    def likes(self) -> None:
        """First page of likes."""
        self.client.get("/v2/me/likes?page_size=20", name="/v2/me/likes")

    @task(1)
    def movie(self) -> None:
        """One movie (public route, signed in)."""
        if self.seen or self.cards:
            movie = random.choice(self.seen or self.cards)
            self.client.get(f"/v2/movies/{movie}", name="/v2/movies/{id}")

    @task(1)
    def room(self) -> None:
        """Open a room, swipe once, read the results."""
        res = self.client.post("/v2/rooms", json={"mood": random.choice(MOODS), "k": 5}, name="/v2/rooms")
        if res.status_code != 201:
            return
        body = res.json()
        code, cards = body["code"], [c["movie_id"] for c in body.get("cards", [])]
        if cards:
            self.client.post(
                f"/v2/rooms/{code}/swipes",
                json={"movie_id": cards[0], "action": "like"},
                name="/v2/rooms/{code}/swipes",
            )
        self.client.get(f"/v2/rooms/{code}/results", name="/v2/rooms/{code}/results")
