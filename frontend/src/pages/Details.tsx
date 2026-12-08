/**
 * Page 4: movie details. A 30-second trailer preview with sound control at the top (progress + timer above the
 * chips), then Watch full trailer / + Save / Seen it, ratings, why we picked it, story and credits, cast, where to
 * watch (stream / rent / buy), more like this, tags and facts. On phones a slim header slides in after the trailer.
 */
import { useQuery } from "@tanstack/react-query";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import type { MovieDetails, Provider } from "@/api/types";
import { ApiError } from "@/api/client";
import { Icon, PlayIcon, type IconName } from "@/components/Icons";
import { LaptopHeader } from "@/components/Layout";
import { ErrorState, Skeleton } from "@/components/States";
import { YearAvailability } from "@/components/MovieRow";
import { LAPTOP, REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { useSaved } from "@/hooks/useSaved";
import { useSwipeAction, type DetailsState } from "@/hooks/useSwipe";
import { useYouTube } from "@/hooks/useYouTube";
import { clock, genreLabel, initials, moviePath, movieIdOf, runtimeText } from "@/lib/format";
import { useShownPercent } from "@/lib/percent";
import { shareLink, shareToast } from "@/lib/share";
import { youtubeWatchUrl } from "@/lib/youtube";
import { getApi } from "@/services";
import { useDeck } from "@/store/deck";
import { sessionState, useSession, type Action } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

export const PREVIEW_SECONDS = 30;

function Hero({ movie, onClose }: { movie: MovieDetails; onClose: () => void }) {
  const autoplay = useSettings((s) => s.autoplay);
  const soundSetting = useSettings((s) => s.sound);
  const reduce = useMedia(REDUCED_MOTION);
  const host = useRef<HTMLDivElement>(null);
  const [asked, setAsked] = useState(false);
  const [elapsed, setElapsed] = useState(0);
  const trailer = movie.trailer;
  const run = !!trailer && ((autoplay && !reduce) || asked);
  const gesture = typeof navigator !== "undefined" && !!navigator.userActivation?.hasBeenActive;
  const yt = useYouTube({
    host,
    videoId: trailer?.youtube_key ?? null,
    start: trailer?.start_seconds ?? 0,
    window: PREVIEW_SECONDS,
    run,
    muted: !(soundSetting && gesture),
    loop: false,
    onTime: setElapsed,
  });
  const shown = Math.min(PREVIEW_SECONDS, elapsed);
  const ended = yt.state === "paused" && shown >= PREVIEW_SECONDS - 1;
  const image = movie.backdrop_url ?? movie.poster_url;
  const live = yt.state === "playing" || yt.state === "paused";
  const { ref: fullRef, mode: fsMode, enter: enterFs, exit: exitFs } = useFullScreen();

  const progress = live ? (
    <div
      className="prog"
      role="progressbar"
      aria-label="Trailer preview"
      aria-valuemin={0}
      aria-valuemax={PREVIEW_SECONDS}
      aria-valuenow={Math.round(shown)}
      aria-valuetext={`${Math.round(shown)} of ${PREVIEW_SECONDS} seconds`}
    >
      <i>
        <b style={{ width: `${(shown / PREVIEW_SECONDS) * 100}%` }} />
      </i>
      <span>
        {clock(shown)} / {clock(PREVIEW_SECONDS)}
      </span>
    </div>
  ) : null;
  const sound = (
    <button
      type="button"
      className="rb"
      aria-label={yt.muted ? "Turn sound on" : "Turn sound off"}
      aria-pressed={!yt.muted}
      onClick={() => yt.setSound(yt.muted)}
    >
      <Icon name={yt.muted ? "mute" : "sound"} />
    </button>
  );
  const playPause = () => (ended ? yt.restart() : yt.toggle());

  return (
    <div
      ref={fullRef}
      className={`dhero${fsMode === "off" ? "" : " fs"}${fsMode === "fake" ? " fs-fake" : ""}`}
      data-testid="hero"
      {...(fsMode === "off"
        ? {}
        : { role: "dialog", "aria-modal": true, "aria-label": `${movie.title} trailer, full screen` })}
    >
      {image ? <img src={image} alt="" /> : null}
      {trailer ? (
        <div
          ref={host}
          className={`yt${yt.state === "playing" || yt.state === "paused" ? " on" : ""}`}
          data-testid="preview"
          data-state={yt.state}
          aria-hidden="true"
        />
      ) : null}
      {fsMode === "off" ? (
        <>
          <div className="dctl">
            <button type="button" className="rb phone-only" aria-label="Close" onClick={onClose}>
              <Icon name="down" />
            </button>
            <span style={{ marginLeft: "auto" }}>
              {trailer && !run ? (
                <button
                  type="button"
                  className="rb"
                  aria-label="Play the trailer preview"
                  onClick={() => setAsked(true)}
                >
                  <Icon name="play" />
                </button>
              ) : null}
              {trailer && ended ? (
                <button type="button" className="rb" aria-label="Replay the preview" onClick={yt.restart}>
                  <Icon name="replay" />
                </button>
              ) : null}
              {trailer && run && yt.state !== "failed" ? (
                <>
                  <button type="button" className="rb" aria-label="Full screen" onClick={enterFs}>
                    <Icon name="expand" />
                  </button>
                  {sound}
                </>
              ) : null}
            </span>
          </div>
          <div className="dover">
            {progress}
            <div className="vt">
              {movie.genres.slice(0, 2).map((g) => (
                <span key={g}>{genreLabel(g)}</span>
              ))}
              {movie.certification ? <span>{movie.certification}</span> : null}
            </div>
            <h1>{movie.title}</h1>
            <div className="meta2">
              {movie.year ? <span>{movie.year}</span> : null}
              {runtimeText(movie.runtime) ? <span>{runtimeText(movie.runtime)}</span> : null}
              {movie.director ? <span>{movie.director}</span> : null}
            </div>
          </div>
        </>
      ) : (
        <>
          {/* paused: our own layer over the player, so YouTube's "More videos" never shows */}
          {yt.state === "playing" ? null : (
            <button
              type="button"
              className="fsbig"
              aria-label={ended ? "Replay the preview" : "Play"}
              onClick={playPause}
            >
              <Icon name={ended ? "replay" : "play"} filled={!ended} />
            </button>
          )}
          <button type="button" className="rb fsx" aria-label="Exit full screen" onClick={exitFs}>
            <Icon name="x" />
          </button>
          <div className="fsbar">
            <button
              type="button"
              className="rb"
              aria-label={yt.state === "playing" ? "Pause" : ended ? "Replay the preview" : "Play"}
              onClick={playPause}
            >
              <Icon
                name={yt.state === "playing" ? "pause" : ended ? "replay" : "play"}
                filled={yt.state !== "playing" && !ended}
              />
            </button>
            {sound}
            {progress}
          </div>
        </>
      )}
    </div>
  );
}

/**
 * Full screen for the trailer: the browser's own (laptops, Android; phones turn sideways where the browser allows),
 * otherwise (iPhone Safari, which only gives full screen to its own video player) the trailer covers the page and
 * turns itself sideways. The same element goes full screen, so the player keeps playing.
 */
const FULL_SCREEN_WAIT_MS = 1200;

function useFullScreen() {
  const ref = useRef<HTMLDivElement>(null);
  const [mode, setMode] = useState<"off" | "native" | "fake">("off");

  const enter = () => {
    const el = ref.current;
    if (!el) return;
    if (document.fullscreenEnabled && typeof el.requestFullscreen === "function") {
      // some embedded browsers never answer: cover the page if full screen has not started within a moment
      const fallback = window.setTimeout(
        () => setMode((m) => (m === "off" ? "fake" : m)),
        FULL_SCREEN_WAIT_MS,
      );
      el.requestFullscreen()
        .then(() => {
          window.clearTimeout(fallback);
          setMode("native");
          const orientation = screen.orientation as ScreenOrientation & {
            lock?: (o: string) => Promise<void>;
          };
          orientation?.lock?.("landscape").catch(() => undefined);
        })
        .catch(() => {
          window.clearTimeout(fallback);
          setMode("fake");
        });
    } else {
      setMode("fake");
    }
  };
  const exit = () => {
    if (document.fullscreenElement) void document.exitFullscreen().catch(() => undefined);
    setMode("off");
  };

  // the browser's Esc (or back gesture) leaves its full screen
  useEffect(() => {
    const onChange = () => {
      if (!document.fullscreenElement) {
        setMode((m) => (m === "native" ? "off" : m));
        screen.orientation?.unlock?.();
      }
    };
    document.addEventListener("fullscreenchange", onChange);
    return () => {
      document.removeEventListener("fullscreenchange", onChange);
      if (document.fullscreenElement) void document.exitFullscreen().catch(() => undefined);
    };
  }, []);

  // the covering version: Esc leaves it, and the page behind does not scroll
  useEffect(() => {
    if (mode !== "fake") return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMode("off");
    };
    const root = document.documentElement;
    const before = root.style.overflow;
    root.style.overflow = "hidden";
    window.addEventListener("keydown", onKey);
    return () => {
      root.style.overflow = before;
      window.removeEventListener("keydown", onKey);
    };
  }, [mode]);

  return { ref, mode, enter, exit };
}

function Logos({ label, list }: { label: string; list: Provider[] }) {
  if (!list.length) return null;
  return (
    <div className="wr">
      <span>{label}</span>
      <ul className="lgs" aria-label={`${label} on`}>
        {list.map((p) => (
          <li key={p.id} className={`lgt${p.is_user_service ? " mine" : ""}`}>
            <b>{p.logo_url ? <img src={p.logo_url} alt="" loading="lazy" /> : p.short_name}</b>
            {p.name}
            {p.is_user_service ? <span className="sr-only"> (your service)</span> : null}
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Opened from the deck's top card (laptop): the deck's choices, then back to the deck. */
type DeckSwipe = (action: Action) => void;

const SWIPED: Record<Action, string> = {
  like: "Liked",
  superlike: "Super liked",
  pass: "Passed",
  seen: "Seen",
};

const DECK_ACTIONS: { action: Action; label: string; icon: IconName; color: string }[] = [
  { action: "pass", label: "Pass", icon: "x", color: "var(--pass-ink)" },
  { action: "superlike", label: "Super like", icon: "star", color: "var(--second-ink)" },
  { action: "like", label: "Like", icon: "heart", color: "var(--main)" },
  { action: "seen", label: "Seen it", icon: "eye", color: "var(--seen-ink)" },
];

/** True when the page was opened from a watch party: solo-only actions (Seen it, swipe more like this) are hidden. */
function useFromParty(): boolean {
  return !!(useLocation().state as DetailsState | null)?.fromParty;
}

function Actions({ movie, laptop, deck }: { movie: MovieDetails; laptop: boolean; deck?: DeckSwipe }) {
  const saved = useSaved();
  const fromParty = useFromParty();
  const seen = useSession((s) => s.seen.some((x) => x.id === movie.id));
  const isSaved = saved.isSaved(movie.id);
  const watch = movie.trailer ? (
    <a
      className="cta"
      href={youtubeWatchUrl(movie.trailer.youtube_key)}
      target="_blank"
      rel="noreferrer noopener"
    >
      <PlayIcon />
      Watch full trailer
    </a>
  ) : null;
  const rest = (
    <>
      <button
        type="button"
        className="ghost2"
        aria-pressed={isSaved}
        disabled={saved.pending}
        onClick={() => saved.toggle(movie.id)}
      >
        {isSaved ? "Saved ✓" : "+ Save"}
      </button>
      {fromParty ? null : (
        <button
          type="button"
          className="ghost2"
          aria-pressed={seen}
          onClick={() => useUi.getState().openSeen(movie)}
        >
          {seen ? "Seen ✓" : "Seen it"}
        </button>
      )}
    </>
  );
  if (laptop && deck) {
    return (
      <>
        <div style={{ display: "grid", gridTemplateColumns: watch ? "2fr 1fr" : "1fr", gap: 8 }}>
          {watch}
          <button
            type="button"
            className="ghost2"
            aria-pressed={isSaved}
            disabled={saved.pending}
            onClick={() => saved.toggle(movie.id)}
          >
            {isSaved ? "Saved ✓" : "+ Save"}
          </button>
        </div>
        <div className="dacts" role="group" aria-label="Swipe this movie">
          {DECK_ACTIONS.map((a) => (
            <button
              key={a.action}
              type="button"
              className="dact"
              style={{ color: a.color }}
              onClick={() => deck(a.action)}
            >
              <Icon name={a.icon} />
              {a.label}
            </button>
          ))}
        </div>
      </>
    );
  }
  if (laptop) {
    return (
      <div style={{ display: "grid", gridTemplateColumns: watch ? "2fr 1fr 1fr" : "1fr 1fr", gap: 8 }}>
        {watch}
        {rest}
      </div>
    );
  }
  if (deck) {
    // phone, opened from the deck: Seen it is in the swipe bar at the bottom
    return (
      <>
        {watch}
        <button
          type="button"
          className="ghost2"
          aria-pressed={isSaved}
          disabled={saved.pending}
          onClick={() => saved.toggle(movie.id)}
        >
          {isSaved ? "Saved ✓" : "+ Save"}
        </button>
      </>
    );
  }
  return (
    <>
      {watch}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>{rest}</div>
    </>
  );
}

function Section({ title, children, quiet }: { title: string; children: ReactNode; quiet?: boolean }) {
  return (
    <>
      <h2 className={quiet ? "dh lap-sr" : "dh"}>{title}</h2>
      {children}
    </>
  );
}

function capital(s: string): string {
  return s.charAt(0).toUpperCase() + s.slice(1);
}

function Body({
  movie,
  laptop,
  onClose,
  deck,
}: {
  movie: MovieDetails;
  laptop: boolean;
  onClose: () => void;
  deck?: DeckSwipe;
}) {
  const navigate = useNavigate();
  const location = useLocation();
  const fromParty = useFromParty();
  const hasMoods = useSession((s) => s.moods.length > 0);
  const shown = useShownPercent();
  const { stream, rent, buy } = movie.providers;
  const ratings = (
    <Section title="Ratings" quiet>
      <div className="rts">
        <div className="rt me">
          Your match<b>{shown(movie.id, movie.ratings.match_percent)}%</b>
        </div>
        <div className="rt">
          IMDb<b>{movie.ratings.imdb != null ? movie.ratings.imdb.toFixed(1) : "–"}</b>
          {movie.ratings.imdb != null ? "/10" : "not rated"}
        </div>
        <div className="rt">
          TMDB<b>{movie.ratings.tmdb != null ? movie.ratings.tmdb.toFixed(1) : "–"}</b>
          {movie.ratings.tmdb != null ? "/10" : "not rated"}
        </div>
      </div>
    </Section>
  );
  const why = (
    <Section title="Why we picked this" quiet>
      <div className="dbox">
        <span>{movie.why.text}</span>
        {movie.why.related_titles.length || movie.why.tags.length ? (
          <div className="minis">
            {movie.why.related_titles.map((r) => (
              <Link key={r.id} to={`/movie/${r.id}`} className="mini-link">
                {r.title}
              </Link>
            ))}
            {movie.why.tags.map((t) => (
              <span key={t}>{t}</span>
            ))}
          </div>
        ) : null}
        <span style={{ color: "var(--muted-text)", fontSize: 11.5 }}>{movie.why.basis}</span>
      </div>
    </Section>
  );
  const story = (
    <>
      <Section title="Story">
        <p className="dtxt">{movie.overview || movie.intro}</p>
      </Section>
      {movie.director || movie.writers.length ? (
        <div className="credits">
          {movie.director ? (
            <span>
              <span>Directed by</span> {movie.director}
            </span>
          ) : null}
          {movie.writers.length ? (
            <span>
              <span>Written by</span> {movie.writers.join(", ")}
            </span>
          ) : null}
        </div>
      ) : null}
      {movie.cast_full.length ? (
        <Section title="Cast">
          {/* scrolls sideways: a focusable region so keyboards can scroll it too */}
          <div className="crow" role="region" aria-label="Cast" tabIndex={0}>
            <ul>
              {movie.cast_full.map((c) => (
                <li key={`${c.name}-${c.character ?? ""}`} className="per">
                  <i aria-hidden="true">
                    {c.photo_url ? <img src={c.photo_url} alt="" loading="lazy" /> : initials(c.name)}
                  </i>
                  {c.name}
                  {c.character ? <small>{c.character}</small> : null}
                </li>
              ))}
            </ul>
          </div>
        </Section>
      ) : null}
      <Section title="Where to watch">
        {stream.length || rent.length || buy.length ? (
          <>
            <Logos label="Stream" list={stream} />
            <Logos label="Rent" list={rent} />
            <Logos label="Buy" list={buy} />
          </>
        ) : (
          <p className="dtxt">Not available to stream, rent or buy in the US right now.</p>
        )}
        <p style={{ margin: 0, fontSize: 11, color: "var(--muted-text)" }}>
          Availability by JustWatch. ✓ = your services
        </p>
      </Section>
    </>
  );
  const more = movie.more_like_this.length ? (
    <>
      <Section title="More like this">
        <div className="more">
          {movie.more_like_this.slice(0, 4).map((c) => (
            <Link key={c.id} to={moviePath(c)} state={fromParty ? location.state : undefined} className="mp">
              <b>
                {c.poster_url ? <img src={c.poster_url} alt="" loading="lazy" /> : null}
                <span>{shown(c.id, c.match_percent)}%</span>
              </b>
              <strong>{c.title}</strong>
              <small>
                <YearAvailability movie={c} />
              </small>
            </Link>
          ))}
        </div>
      </Section>
      {fromParty ? null : (
        <button
          type="button"
          className="ghost2"
          onClick={() => {
            useSession.getState().setSeed({ id: movie.id, title: movie.title });
            navigate(hasMoods ? "/swipe" : "/mood");
          }}
        >
          Swipe more like {movie.title}
        </button>
      )}
    </>
  ) : null;
  const facts = [
    movie.facts.certification ? `Rated ${movie.facts.certification}` : null,
    movie.facts.release_year ? String(movie.facts.release_year) : null,
    movie.facts.language || null,
    movie.facts.runtime_text,
  ].filter((x): x is string => !!x);
  const tail = (
    <>
      {movie.keywords.length ? (
        <div className="minis" aria-label="Tags">
          {movie.keywords.slice(0, 8).map((k) => (
            <span key={k}>{capital(k)}</span>
          ))}
        </div>
      ) : null}
      {facts.length ? (
        <p className="facts">
          {facts.map((f) => (
            <span key={f}>{f}</span>
          ))}
        </p>
      ) : null}
    </>
  );

  if (laptop) {
    return (
      <div className="ldet">
        <Hero movie={movie} onClose={onClose} />
        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <Actions movie={movie} laptop deck={deck} />
          {ratings}
          {why}
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {story}
          {more}
          {tail}
        </div>
      </div>
    );
  }
  return (
    <div className={deck ? "dsc has-dbar" : "dsc"}>
      <Hero movie={movie} onClose={onClose} />
      <Actions movie={movie} laptop={false} deck={deck} />
      {ratings}
      {why}
      {story}
      {more}
      {tail}
      {deck ? (
        // phone, opened from the deck: the deck's four choices stay at the bottom while the page scrolls
        <div className="dbar" role="group" aria-label="Swipe this movie">
          {DECK_ACTIONS.map((a) => (
            <button
              key={a.action}
              type="button"
              className="dact"
              style={{ color: a.color }}
              onClick={() => deck(a.action)}
            >
              <Icon name={a.icon} />
              {a.label}
            </button>
          ))}
        </div>
      ) : null}
    </div>
  );
}

export default function Details() {
  const { idSlug } = useParams();
  const id = movieIdOf(idSlug);
  const laptop = useMedia(LAPTOP);
  const navigate = useNavigate();
  const location = useLocation();
  const services = useSettings((s) => s.services);
  const moods = useSession((s) => s.moods);
  const [stuck, setStuck] = useState(false);
  const sentinel = useRef<HTMLDivElement>(null);
  const swipe = useSwipeAction();
  const fromDeck = (location.state as DetailsState | null)?.fromDeck === true;
  const top = useDeck((s) => s.cards[0]);
  const shown = useShownPercent();

  const query = useQuery({
    queryKey: ["movie", id, moods.join(), services.join()],
    enabled: id !== null,
    retry: (count, error) => !(error instanceof ApiError && error.status === 404) && count < 1,
    queryFn: () => {
      const s = useSession.getState();
      const body = s.moods.length ? sessionState(s, services) : { services };
      return getApi().movie(idSlug ?? String(id), body);
    },
  });
  const movie = query.data;

  useEffect(() => {
    window.scrollTo(0, 0);
  }, [id]);

  useEffect(() => {
    const el = sentinel.current;
    if (!el || laptop) return;
    const io = new IntersectionObserver(([e]) => setStuck(!!e && !e.isIntersecting), { threshold: 0 });
    io.observe(el);
    return () => io.disconnect();
  }, [laptop, movie?.id]);

  useEffect(() => {
    if (movie) document.title = `${movie.title} · VibeSpace`;
    return () => {
      document.title = "VibeSpace";
    };
  }, [movie]);

  const partyCode = (location.state as DetailsState | null)?.fromParty;
  const close = () => {
    if (location.key !== "default") navigate(-1);
    else navigate(partyCode ? `/party/${encodeURIComponent(partyCode)}` : "/swipe");
  };
  // laptop, opened from the deck and still its top card: swipe it here, then back to the deck (or on to the match)
  const deckCard = fromDeck && movie && top?.id === movie.id ? top : null;
  const onDeck: DeckSwipe | undefined = deckCard
    ? (action) => {
        if (swipe(deckCard, action)) return;
        // back on the deck the next card is up: say what happened to this one (Seen it asks instead)
        if (action !== "seen") useUi.getState().showToast(`${SWIPED[action]} ${deckCard.title}`);
        close();
      }
    : undefined;
  const onDeckRef = useRef(onDeck);
  useEffect(() => {
    onDeckRef.current = onDeck;
  });
  const hasDeck = !!deckCard;
  useEffect(() => {
    if (!hasDeck) return;
    // ← and → only: ↑ and ↓ keep scrolling the page
    const onKey = (e: KeyboardEvent) => {
      if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
      const t = e.target as HTMLElement | null;
      if (t && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      if (document.querySelector('[aria-modal="true"]')) return;
      const action = e.key === "ArrowLeft" ? "pass" : e.key === "ArrowRight" ? "like" : null;
      if (!action) return;
      e.preventDefault();
      onDeckRef.current?.(action);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [hasDeck]);
  const share = async () => {
    if (!movie) return;
    const s = useSession.getState();
    try {
      const { url } = await getApi().share({
        movie_id: movie.id,
        moods: s.moods.length ? s.moods : ["cozy"],
        match_percent: shown(movie.id, movie.match_percent),
      });
      const note = shareToast(
        await shareLink(
          {
            title: `${movie.title} on VibeSpace`,
            text: `${movie.title} (${shown(movie.id, movie.match_percent)}% match)`,
            url,
          },
          !laptop,
        ),
      );
      if (note) useUi.getState().showToast(note);
    } catch {
      useUi.getState().showToast("Couldn't share. Try again.");
    }
  };

  let content: ReactNode;
  if (id === null || (query.error instanceof ApiError && query.error.status === 404)) {
    content = (
      <div className="page">
        <ErrorState
          title="We couldn't find that movie"
          message="It may have been removed from the catalog."
        />
        <Link to="/swipe" className="ghost2">
          Back to swiping
        </Link>
      </div>
    );
  } else if (query.isError) {
    content = (
      <div className="page">
        <ErrorState
          title="Something went wrong"
          message="We couldn't load this movie."
          onRetry={() => void query.refetch()}
        />
      </div>
    );
  } else if (!movie) {
    content = (
      <div className={laptop ? "ldet" : "dsc"} aria-busy="true">
        <Skeleton className="dhero" />
        <Skeleton style={{ height: 44, borderRadius: 999 }} />
        <Skeleton style={{ height: 120, borderRadius: 12 }} />
      </div>
    );
  } else {
    content = (
      <>
        <Body movie={movie} laptop={laptop} onClose={close} deck={onDeck} />
      </>
    );
  }

  return (
    <div className="shell">
      {laptop ? (
        <LaptopHeader
          right={
            <span style={{ display: "flex", gap: 8 }}>
              {movie ? (
                <button type="button" className="x6" aria-label="Share" onClick={() => void share()}>
                  <Icon name="share" />
                </button>
              ) : null}
              <button type="button" className="x6" aria-label="Close" onClick={close}>
                <Icon name="x" />
              </button>
            </span>
          }
        />
      ) : movie ? (
        <div className={`dsticky${stuck ? " show" : ""}`} aria-hidden={!stuck}>
          <button type="button" className="rb" aria-label="Close" onClick={close} tabIndex={stuck ? 0 : -1}>
            <Icon name="down" />
          </button>
          <div>
            <strong>{movie.title}</strong>
            <small>{shown(movie.id, movie.match_percent)}% match</small>
          </div>
          <button
            type="button"
            className="rb"
            aria-label="Share"
            onClick={() => void share()}
            tabIndex={stuck ? 0 : -1}
          >
            <Icon name="share" />
          </button>
        </div>
      ) : null}
      <main id="main" style={{ position: "relative" }}>
        <div
          ref={sentinel}
          style={{ position: "absolute", top: 220, height: 1, width: 1 }}
          aria-hidden="true"
        />
        {content}
      </main>
    </div>
  );
}
