"""The one scoring function of the app: session vector, match %, vibe tags, "why" and the match meter.

Every place that shows a movie (card, details, match screen, Matches) scores it with :func:`score_movie` for the
same session, so the match %, the vibe tags and the "why" are always the same.

- **Stateless replay.** The session vector starts at the target and replays the session's lists with the
  ``/v2`` rule (:func:`app.v2.recommend.session_math.update_session`): like ``+0.3``, super like ``+0.6`` (double),
  pass and "Not for me" ``-0.15``, "Loved it" ``+0.3``, clipped to [0, 1]. The lists are replayed in a fixed
  order (passes, likes, super likes, seen answers), so the same lists always give the same vector.
- **Match %.** The weighted DNA match score ``1 - sum_d w_d |dna_d - q_d|`` (minus the feeling penalty; the
  ``/v2`` :func:`~app.v2.recommend.rankers.match_scores`) mapped to 0-100 with
  ``100 * clip((s - lo) / (hi - lo), 0, 1) ** gamma``; ``lo``, ``hi`` and ``gamma`` are calibrated on the catalog
  (``configs/api.yaml``, ``scripts/calibrate_match.py``) so typical top cards land at about 75-95%. Monotonic.
- **Vibe tags.** Plain words for the movie's strongest DNA dimensions, weighted by how much they matter for the
  session (2-3 per card).
- **Why.** Templates only: the top vibes the movie shares with the session target, keywords it shares with the
  movies liked or super-liked tonight, and the liked titles most similar to it.
- **Match meter** (contract D2): fit (each like's match %) + consistency (liked DNA clusters) + lead (a clear
  winner), ready at 75; ``meter.formula: counter`` keeps the v2 likes x4 + super likes x8.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.exclusion import excluded_ids, match_pool
from app.v2.config import SessionRates
from app.v2.recommend.session_math import update_session

APP_RATES = SessionRates(like=0.3, love=0.6, skip=0.15)

# dimension -> (word when high, word when low or None)
VIBE_WORDS: dict[str, tuple[str, str | None]] = {
    "inspiration": ("Uplifting", None),
    "darkness": ("Dark", "Light-hearted"),
    "humor": ("Funny", None),
    "romance": ("Romantic", None),
    "suspense": ("Gripping", "Easygoing"),
    "complexity": ("Mind-bending", "Easy watch"),
    "energy": ("High-energy", "Calm"),
    "hopefulness": ("Feel-good", "Bleak"),
    "realism": ("True-to-life", "Fantastical"),
    "intensity": ("Intense", "Gentle"),
    "pace": ("Fast-paced", "Slow-burn"),
    "emotional_intensity": ("Emotional", None),
}
# the same vibes as they read inside a sentence
VIBE_PHRASES: dict[str, tuple[str, str | None]] = {
    "inspiration": ("uplifting", None),
    "darkness": ("dark", "light-hearted"),
    "humor": ("funny", None),
    "romance": ("romantic", None),
    "suspense": ("gripping", "easygoing"),
    "complexity": ("mind-bending", "easy to follow"),
    "energy": ("high-energy", "calm"),
    "hopefulness": ("hopeful", "bleak"),
    "realism": ("true to life", "fantastical"),
    "intensity": ("intense", "gentle"),
    "pace": ("fast-paced", "slow-burning"),
    "emotional_intensity": ("full of heart", None),
}
HIGH = 0.62
LOW = 0.3
# energy and pace correlate ~0.85 in mapping v1: one card never says both "High-energy" and "Fast-paced"
DUPLICATE_GROUPS: tuple[frozenset[str], ...] = (frozenset({"energy", "pace"}),)
# "Mind-bending" needs more than the complexity dimension (weak in v1): the D1 keyword signal or a supporting genre
MIND_BENDING_GENRES = frozenset({"science_fiction", "mystery", "Sci-Fi", "Science Fiction", "Mystery"})
KEYWORD_MOODS = frozenset({"mind_blown", "thoughtful"})
BASIS_SWIPES = "Based on your mood and swipes"
BASIS_MOOD = "Based on your mood"
# keywords too generic to say "the ... stories you liked"
GENERIC_KEYWORDS = frozenset(
    {
        "duringcreditsstinger",
        "aftercreditsstinger",
        "woman director",
        "based on novel or book",
        "sequel",
        "based on comic",
        "remake",
        "biography",
        "new york city",
        "los angeles, california",
        "murder",
        "friendship",
        "love",
        "family",
        "death",
        "husband wife relationship",
        "father son relationship",
        "mother daughter relationship",
        "father daughter relationship",
        "mother son relationship",
        "investigation",
        "police",
        "money",
        "dying and death",
        "violence",
        "revenge",
        "relationship",
        "duty",
        "sex",
        "nudity",
        "male nudity",
        "female nudity",
        "drug",
        "based on true story",
        "anime",
        "short film",
        "loss of loved one",
    }
)


@dataclass(frozen=True)
class MatchCalibration:
    """Parameters of the match % mapping."""

    lo: float = 0.70
    hi: float = 0.97
    gamma: float = 0.6

    def percent(self, score: float) -> int:
        """0-100, monotonic in ``score``."""
        return int(round(self.exact(score)))

    def exact(self, score: float) -> float:
        """The match % before rounding (the meter's lead compares close candidates)."""
        span = max(self.hi - self.lo, 1e-9)
        x = min(max((float(score) - self.lo) / span, 0.0), 1.0)
        return 100.0 * x**self.gamma


@dataclass
class Session:
    """What the browser sent (validated), as plain ids."""

    moods: list[str]
    feeling: str | None = None
    services: list[int] = field(default_factory=list)
    liked: list[int] = field(default_factory=list)
    superliked: list[int] = field(default_factory=list)
    passed: list[int] = field(default_factory=list)
    seen: list[tuple[int, str | None]] = field(default_factory=list)
    seed_movie_id: int | None = None
    exclude: list[int] = field(default_factory=list)

    @property
    def swiped(self) -> bool:
        """True once the viewer has swiped or rated anything."""
        return bool(self.liked or self.superliked or self.passed or self.seen)

    def excluded(self) -> set[int]:
        """Movies never to suggest in this session (the shared rule in ``app.exclusion``)."""
        return excluded_ids(
            liked=self.liked,
            superliked=self.superliked,
            passed=self.passed,
            seen=(m for m, _ in self.seen),
            earlier=self.exclude,
            seed=self.seed_movie_id,
        )

    def positive(self) -> list[tuple[int, str]]:
        """Liked movies, super likes first: ``(movie_id, "superliked" | "liked")``."""
        out = [(m, "superliked") for m in self.superliked]
        out += [(m, "liked") for m in self.liked if m not in self.superliked]
        out += [(m, "liked") for m, r in self.seen if r == "loved" and m not in self.superliked and m not in self.liked]
        return out

    def match_candidates(self, pool: str = "liked") -> list[tuple[int, str]]:
        """Movies that may be revealed as the match: liked or super liked, never one already seen.

        A "seen it, loved it" answer still shapes the taste (``positive``) but the viewer has
        watched that film, so it cannot be tonight's pick.
        """
        return match_pool(self.positive(), (m for m, _ in self.seen), self.exclude, pool)


def replay_steps(session: Session) -> list[tuple[int, str]]:
    """``(movie_id, action)`` in the fixed replay order (actions in the ``/v2`` vocabulary)."""
    steps = [(m, "skip") for m in session.passed]
    steps += [(m, "like") for m in session.liked]
    steps += [(m, "love") for m in session.superliked]
    for movie_id, rating in session.seen:
        if rating == "loved":
            steps.append((movie_id, "like"))
        elif rating == "not_for_me":
            steps.append((movie_id, "skip"))
    return steps


def session_vector(
    start: np.ndarray, steps: Iterable[tuple[int, str]], dna_of: Any, rates: SessionRates = APP_RATES
) -> np.ndarray:
    """Replay ``steps`` from ``start``; movies without DNA are skipped."""
    s = np.asarray(start, dtype=np.float64).copy()
    for movie_id, action in steps:
        dna = dna_of(movie_id)
        if dna is not None:
            s = update_session(s, dna, action, rates)
    return s


def mind_bending_ok(signal_mindbend: bool, signal_score: float, genres: Iterable[str], min_score: float = 0.3) -> bool:
    """May this movie be called "Mind-bending"? Only with the keyword flag, a keyword score or a supporting genre."""
    return bool(signal_mindbend or signal_score >= min_score or MIND_BENDING_GENRES & set(genres))


def _dedupe(
    scored: list[tuple[float, str, str]], mind_bending: bool, taken: Iterable[str] = ()
) -> list[tuple[float, str, str]]:
    """Strongest first; drop a second word from one duplicate group and unsupported "mind-bending".

    ``taken``: dimensions already shown (their duplicate groups are used up).
    """
    out: list[tuple[float, str, str]] = []
    used: set[frozenset[str]] = {g for g in DUPLICATE_GROUPS if g & set(taken)}
    for item in sorted(scored, key=lambda t: -t[0]):
        dim = item[2]
        if dim == "complexity" and item[1].lower().startswith("mind-bending") and not mind_bending:
            continue
        group = next((g for g in DUPLICATE_GROUPS if dim in g), None)
        if group is not None:
            if group in used:
                continue
            used.add(group)
        out.append(item)
    return out


def vibe_tags(
    dna: np.ndarray, weights: np.ndarray, dimensions: Sequence[str], n: int = 3, mind_bending: bool = True
) -> list[str]:
    """2-3 plain words for the movie's strongest dimensions, weighted by what matters for the session.

    Never both words of one duplicate group (energy / pace); "Mind-bending" only when ``mind_bending`` allows it.
    """
    scored: list[tuple[float, str, str]] = []
    for i, d in enumerate(dimensions):
        high, low = VIBE_WORDS[d]
        v = float(dna[i])
        importance = 0.5 + 6.0 * float(weights[i])  # weights sum to 1 over 12 dimensions (mean ~0.083)
        if v >= HIGH:
            scored.append(((v - 0.5) * importance, high, d))
        elif low is not None and v <= LOW:
            scored.append(((0.5 - v) * importance, low, d))
    kept = _dedupe(scored, mind_bending)
    tags = [w for _, w, _ in kept[:n]]
    if len(tags) < 2:  # a very average movie: name its strongest remaining dimensions anyway
        shown = {d for _, w, d in kept if w in tags}
        extra = [(float(dna[i]), VIBE_WORDS[d][0], d) for i, d in enumerate(dimensions) if d not in shown]
        for _, word, _ in _dedupe(extra, mind_bending, shown):
            if word not in tags:
                tags.append(word)
            if len(tags) >= 2:
                break
    return tags


def shared_vibes(
    dna: np.ndarray, target: np.ndarray, weights: np.ndarray, dimensions: Sequence[str], mind_bending: bool = True
) -> list[str]:
    """Up to 3 vibes (sentence phrases) the movie shares with the session target, most important first."""
    out: list[tuple[float, str, str]] = []
    for i, d in enumerate(dimensions):
        high, low = VIBE_PHRASES[d]
        m, t = float(dna[i]), float(target[i])
        if m >= HIGH and t >= 0.55:
            out.append((float(weights[i]) * m * t, high, d))
        elif low is not None and m <= LOW and t <= 0.45:
            out.append((float(weights[i]) * (1 - m) * (1 - t), low, d))
    return [p for _, p, _ in _dedupe(out, mind_bending)[:3]]


def join_words(words: Sequence[str]) -> str:
    """ "a", "a and b", "a, b and c"."""
    words = list(words)
    if not words:
        return ""
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " and " + words[-1]


def related_titles(
    dna: np.ndarray,
    movie_id: int,
    liked: Sequence[tuple[int, str]],
    dna_of: Any,
    title_of: Any,
    n: int = 2,
    max_distance: float = 3.0,
) -> list[tuple[int, str, str]]:
    """Liked / super-liked movies most like this one: ``(movie_id, title, "liked" | "superliked")``.

    Similarity is the L1 DNA distance over the 12 dimensions; movies farther than ``max_distance`` (an average
    difference of 0.25 per dimension) are not "like" this one.
    """
    out: list[tuple[float, int, int, str, str]] = []
    for other, kind in liked:
        other_dna = dna_of(other) if other != movie_id else None
        title = title_of(other) if other_dna is not None else None
        if other_dna is None or not title:
            continue
        dist = float(np.abs(np.asarray(other_dna, dtype=np.float64) - dna).sum())
        if dist <= max_distance:
            out.append((dist, 0 if kind == "superliked" else 1, other, str(title), kind))
    out.sort(key=lambda t: (t[0], t[1]))
    return [(m, t, k) for _, _, m, t, k in out[:n]]


# keyword shapes that do not read as "the ... stories" (sources, credits, relationships)
UNSPEAKABLE_PREFIXES = ("based on ", "inspired by ", "adaptation", "remake", "sequel", "duringcredits", "aftercredits")
UNSPEAKABLE_SUFFIXES = (" relationship", " director", "stinger")


def speakable(keyword: str) -> bool:
    """Whether ``keyword`` fits "like the <keyword> stories you liked tonight"."""
    return (
        keyword not in GENERIC_KEYWORDS
        and not keyword.startswith(UNSPEAKABLE_PREFIXES)
        and not keyword.endswith(UNSPEAKABLE_SUFFIXES)
    )


def shared_keyword(movie_keywords: Sequence[str], liked_keywords: Iterable[Sequence[str]]) -> str | None:
    """The most common specific keyword the movie shares with the liked movies."""
    mine = {k.lower() for k in movie_keywords if speakable(k.lower())}
    if not mine:
        return None
    counts: Counter[str] = Counter()
    for keywords in liked_keywords:
        for k in {k.lower() for k in keywords} & mine:
            counts[k] += 1
    if not counts:
        return None
    best = sorted(counts.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[0][0]
    return best if len(best) <= 24 and "," not in best else None


def why_text(
    vibes: Sequence[str],
    moods: Sequence[str],
    related: Sequence[tuple[int, str, str]],
    keyword: str | None,
    swiped: bool,
    idea: str | None = None,
) -> str:
    """One sentence from templates; ``idea`` is the movie's strongest complexity keyword (Mind-blown / Thoughtful)."""
    vibe = join_words(vibes) if vibes else "a strong fit"
    head = vibe[0].upper() + vibe[1:]
    if idea:
        head = f"{head}, built around {idea}"
    mood_text = join_words([m.lower() for m in moods])
    if swiped and related:
        verb = "super-liked" if related[0][2] == "superliked" else "liked"
        if keyword:
            return f"{head}, like the {keyword} stories you {verb} tonight."
        return f"{head}, a lot like {related[0][1]}, which you {verb} tonight."
    if swiped:
        return f"{head}, in step with what you've been liking tonight."
    if mood_text in ("", "any"):
        return f"{head}: right for any night."
    article = "an" if mood_text[0] in "aeiou" else "a"
    return f"{head}: right for {article} {mood_text} night."


def keyword_idea(moods: Iterable[str], keywords: Sequence[str]) -> str | None:
    """The movie's strongest speakable complexity keyword, for Mind-blown and Thoughtful sessions only."""
    if not KEYWORD_MOODS & set(moods):
        return None
    for k in keywords:  # strongest first (app/signals.py)
        if speakable(k) and len(k) <= 24:
            return k
    return None


@dataclass(frozen=True)
class MeterSettings:
    """Match meter (contract D2): ``smart`` = fit + consistency + lead; ``counter`` = v2's likes x4 + super likes x8."""

    formula: str = "smart"
    ready_at: int = 75
    fit_per_like: float = 4.0  # each like adds fit_per_like x (its match % / fit_ref_percent)
    fit_ref_percent: float = 80.0
    keyword_fit_points: float = 25.0  # keyword moods: a like's fit % also counts the deck's keyword boost (x points)
    superlike_factor: float = 2.0
    consistency_max: float = 15.0  # liked Movie DNA clusters (mean absolute deviation from the centroid)
    spread_full: float = 0.08  # spread at or below this earns the full consistency (tight sessions about 0.06)
    spread_zero: float = 0.20  # spread at or above this earns none (random likes about 0.22)
    consistency_full_at: int = 4  # likes needed before consistency counts fully (ramps from 2)
    lead_max: float = 20.0  # top candidate's match score vs the mean of the next three
    lead_span: float = 0.006  # a lead of this much match score earns the full lead_max (likes in a consistent
    # session lead by about 0.005-0.015; the match % saturates at 100, so raw scores are compared)


def counter_meter(n_liked: int, n_superliked: int, scores: Sequence[float] = ()) -> dict[str, Any]:
    """The v2 meter: likes x4 + super likes x8 (cap 100), ready at 75 (``meter.formula: counter``)."""
    percent = min(100, 4 * int(n_liked) + 8 * int(n_superliked))
    return {
        "percent": percent,
        "ready": percent >= 75,
        "lead": _score_lead(scores),
        "reason": meter_reason(percent >= 75, int(n_liked) + int(n_superliked), 0.0, 0.0, None),
        "components": {"fit": percent, "consistency": 0, "lead": 0},
    }


def _score_lead(scores: Sequence[float]) -> float:
    """Top score minus the mean of the next three (0 with fewer than two)."""
    if len(scores) < 2:
        return 0.0
    rest = [float(s) for s in scores[1:4]]
    return round(float(scores[0]) - sum(rest) / len(rest), 4)


def liked_spread(dna: np.ndarray) -> float:
    """Mean absolute deviation of liked movies' DNA from their centroid (0 = identical)."""
    if len(dna) < 2:
        return 0.0
    return float(np.abs(dna - dna.mean(axis=0)).mean())


def meter_reason(ready: bool, n_likes: int, consistency: float, lead: float, top_title: str | None) -> str:
    """One sentence for the meter sheet (template, no free text)."""
    if n_likes == 0:
        return "Like a few movies and the meter starts to fill."
    if ready:
        return f"Ready: your likes agree and {top_title} stands out." if top_title else "Ready to reveal your match."
    if n_likes >= 3 and consistency < 5:
        return "Your likes point in different directions; a few more will sharpen the picture."
    if n_likes >= 4 and lead < 5:
        return "Close call between your top picks; keep swiping to break the tie."
    return f"Getting there: {n_likes} {'like fits' if n_likes == 1 else 'likes fit'} tonight's mood."


def smart_meter(
    likes: Sequence[tuple[float, str]],
    liked_dna: np.ndarray,
    candidate_scores: Sequence[float],
    settings: MeterSettings,
    top_title: str | None = None,
    scores: Sequence[float] = (),
) -> dict[str, Any]:
    """Match meter from how well tonight's likes fit, how consistent they are and how clear the winner is.

    ``likes``: (match %, "liked" | "superliked") per liked movie; ``liked_dna``: their DNA rows;
    ``candidate_scores``: match candidates' match scores (with the super-like bonus), best first.
    """
    s = settings
    fit = sum(
        s.fit_per_like * (pct / s.fit_ref_percent) * (s.superlike_factor if kind == "superliked" else 1.0)
        for pct, kind in likes
    )
    n = len(likes)
    consistency = 0.0
    if n >= 2:
        span = max(s.spread_zero - s.spread_full, 1e-9)
        tight = min(max((s.spread_zero - liked_spread(liked_dna)) / span, 0.0), 1.0)
        ramp = min(1.0, (n - 1) / max(s.consistency_full_at - 1, 1))
        consistency = s.consistency_max * tight * ramp
    lead = 0.0
    if len(candidate_scores) >= 2:
        top, rest = candidate_scores[0], list(candidate_scores[1:4])
        gap = top - sum(rest) / len(rest)
        lead = s.lead_max * min(max(gap / s.lead_span, 0.0), 1.0) * min(1.0, len(rest) / 3)
    percent = int(min(100, round(fit + consistency + lead)))
    ready = percent >= s.ready_at
    return {
        "percent": percent,
        "ready": ready,
        "lead": _score_lead(scores),
        "reason": meter_reason(ready, n, consistency, lead, top_title),
        "components": {"fit": round(fit, 1), "consistency": round(consistency, 1), "lead": round(lead, 1)},
    }
