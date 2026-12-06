"""The one rule for which movies may be suggested: every endpoint that suggests movies uses it.

A movie the viewer already reacted to is never suggested again: liked, super liked, passed or
marked "seen it" (any rating, or none) in this session; for a guest, also the ids the browser
remembers from earlier evenings (``exclude``); for a signed-in viewer, also every stored swipe,
seen answer and past match; and in seed mode ("more like this"), the seed movie itself.

Endpoints covered: ``/api/recommendations`` (deck), ``/api/match`` (runners-up and the deck
fill-in), ``/api/movies/{id}`` (more like this), ``/api/movies/{id}/similar``, seed mode,
``/v2`` session cards and the signed-in history.

**Match policy.** The match reveal is "the liked movie that best fits tonight": its winner is
picked from tonight's likes and super likes (never one that is also marked seen, see
``match_pool``); every other suggestion, including the runners-up fill-in when there are too
few likes, comes from fresh candidates only (``suggestable``). ``ApiSettings.match_pool``
(``liked`` | ``fresh``) switches the winner to fresh candidates only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TypeVar

T = TypeVar("T")


def excluded_ids(
    *,
    liked: Iterable[int] = (),
    superliked: Iterable[int] = (),
    passed: Iterable[int] = (),
    seen: Iterable[int] = (),
    earlier: Iterable[int] = (),
    stored: Iterable[int] = (),
    seed: int | None = None,
) -> set[int]:
    """Every movie id that must never be suggested for this viewer right now."""
    out = {int(m) for group in (liked, superliked, passed, seen, earlier, stored) for m in group}
    if seed is not None:
        out.add(int(seed))
    return out


def suggestable(items: Sequence[T], excluded: set[int], key: Callable[[T], int] | None = None) -> list[T]:
    """``items`` without excluded movies and without repeats, order kept (the last guard before a response)."""
    out: list[T] = []
    kept: set[int] = set()
    for item in items:
        movie_id = int(key(item)) if key is not None else int(item)  # type: ignore[call-overload]
        if movie_id in excluded or movie_id in kept:
            continue
        kept.add(movie_id)
        out.append(item)
    return out


def match_pool(
    positives: Sequence[tuple[int, str]], seen: Iterable[int], earlier: Iterable[int] = (), pool: str = "liked"
) -> list[tuple[int, str]]:
    """Movies the match may reveal: tonight's likes minus anything seen or from an earlier evening.

    ``pool="fresh"`` returns nothing (the winner then comes from fresh candidates only).
    """
    if pool == "fresh":
        return []
    blocked = {int(m) for m in seen} | {int(m) for m in earlier}
    return [(m, kind) for m, kind in positives if int(m) not in blocked]
