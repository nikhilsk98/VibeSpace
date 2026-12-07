/**
 * Page 7: Matches. Tonight: tonight's match pinned on top with its runners-up, then what you liked (hearts) and
 * super-liked (stars), and
 * movies you've seen but not rated yet. Saved (signed in): saved for later and past matches; guests are asked to sign in.
 */
import { useQuery } from "@tanstack/react-query";
import { useId, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { AvailabilityLine } from "@/components/AvailabilityLine";
import { Icon } from "@/components/Icons";
import { Frame, LaptopHeader, Who, Wordmark } from "@/components/Layout";
import { MovieRow } from "@/components/MovieRow";
import { Empty, ErrorState, Skeleton } from "@/components/States";
import { LAPTOP, useMedia } from "@/hooks/useMedia";
import { useSaved } from "@/hooks/useSaved";
import { cleanTonight, matchExcluded } from "@/lib/exclude";
import { moviePath, shortDate } from "@/lib/format";
import { moodsText } from "@/lib/moods";
import { useShownPercent } from "@/lib/percent";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { useSession } from "@/store/session";
import { useUi } from "@/store/ui";

type Tab = "tonight" | "saved";

function Liked({ superliked }: { superliked: boolean }) {
  return (
    <span className="k" style={{ color: superliked ? "var(--second)" : "var(--main)", display: "flex" }}>
      <Icon name={superliked ? "star" : "heart"} filled />
      <span className="sr-only">{superliked ? "Super liked" : "Liked"}</span>
    </span>
  );
}

function Tonight() {
  const stored = useSession((s) => s.match);
  const swipes = useSession((s) => s.swipes);
  const seen = useSession((s) => s.seen);
  const match = cleanTonight(stored, matchExcluded({ swipes, seen }));
  const liked = swipes.filter((s) => s.action === "like" || s.action === "superlike").reverse();
  const runnersUp = match?.result.runners_up ?? [];
  const swipeOf = (id: number) => swipes.find((s) => s.id === id);
  // one number per movie: the % it was shown with tonight
  const shown = useShownPercent();
  // the match and its runners-up are listed above: the liked list leaves them out instead of repeating them
  const above = new Set(match ? [match.result.movie.id, ...runnersUp.map((c) => c.id)] : []);
  const alsoLiked = liked.filter((s) => !above.has(s.id));
  const later = seen
    .filter((x) => x.rating === null)
    .map((x) => swipes.find((s) => s.id === x.id)?.card)
    .filter((c) => c !== undefined);
  if (!match && !liked.length && !later.length) {
    return (
      <Empty title="Nothing yet tonight">
        <span>Swipe a few trailers and the movies you like show up here.</span>
        {/* through the mood check (last mood still picked): a new night may want a new mood */}
        <Link to="/mood" className="cta" style={{ width: "auto", padding: "0 22px" }}>
          Start swiping
        </Link>
      </Empty>
    );
  }
  return (
    <>
      {match ? (
        <Link to={moviePath(match.result.movie)} className="pin">
          <span className="ps">
            {match.result.movie.poster_url ? <img src={match.result.movie.poster_url} alt="" /> : null}
          </span>
          <div>
            <small>TONIGHT&apos;S MATCH</small>
            <strong>{match.result.movie.title}</strong>
            <p>
              {moodsText(match.moods)} ·{" "}
              <AvailabilityLine
                result={{
                  availability_text:
                    match.result.movie.availability_summary.charAt(0).toUpperCase() +
                    match.result.movie.availability_summary.slice(1),
                  movie: match.result.movie,
                }}
              />
            </p>
          </div>
          <b>{shown(match.result.movie.id, match.result.match_percent)}%</b>
        </Link>
      ) : null}
      {runnersUp.length ? (
        <>
          <h2 className="when">Runners-up</h2>
          <ul className="lst">
            {runnersUp.map((c) => {
              const swipe = swipeOf(c.id);
              return (
                <MovieRow
                  key={c.id}
                  movie={c}
                  icon={
                    swipe && swipe.action !== "pass" && swipe.action !== "seen" ? (
                      <Liked superliked={swipe.action === "superlike"} />
                    ) : undefined
                  }
                  percent={shown(c.id, c.match_percent)}
                />
              );
            })}
          </ul>
        </>
      ) : null}
      {alsoLiked.length ? (
        <>
          <h2 className="when">{match ? "Also liked tonight" : "You liked tonight"}</h2>
          <ul className="lst">
            {alsoLiked.map((s) => (
              <MovieRow
                key={s.id}
                movie={s.card}
                icon={<Liked superliked={s.action === "superlike"} />}
                percent={shown(s.id, s.card.match_percent)}
              />
            ))}
          </ul>
        </>
      ) : null}
      {later.length ? (
        <>
          <h2 className="when">Seen it, rate when you&apos;re ready</h2>
          <ul className="lst">
            {later.map((c) => (
              <MovieRow
                key={c.id}
                movie={c}
                action={
                  <button type="button" className="ghost2 rate" onClick={() => useUi.getState().openSeen(c)}>
                    Rate
                  </button>
                }
              />
            ))}
          </ul>
        </>
      ) : null}
    </>
  );
}

function Saved() {
  const uid = useAuth((s) => s.user?.uid ?? null);
  const saved = useSaved();
  const shown = useShownPercent();
  const history = useQuery({
    queryKey: ["history", uid],
    queryFn: () => getApi().history(),
    enabled: !!uid,
    staleTime: 60_000,
  });
  if (!uid) {
    return (
      <Empty title="Nothing saved in guest mode">
        <span>Sign in to keep your matches, super likes and saved movies from every visit.</span>
        <button
          type="button"
          className="cta"
          style={{ width: "auto", padding: "0 22px", marginTop: 6 }}
          onClick={() => useUi.getState().openSignIn()}
        >
          Sign in
        </button>
      </Empty>
    );
  }
  if (saved.list.isError || history.isError) {
    return (
      <ErrorState
        title="Something went wrong"
        message="We couldn't load your saved movies."
        onRetry={() => {
          void saved.list.refetch();
          void history.refetch();
        }}
      />
    );
  }
  if (saved.list.isPending || history.isPending) {
    return (
      <div aria-busy="true" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
        {[0, 1, 2].map((i) => (
          <Skeleton key={i} style={{ height: 56, borderRadius: 10 }} />
        ))}
      </div>
    );
  }
  const items = saved.list.data?.items ?? [];
  const past = history.data?.items ?? [];
  if (!items.length && !past.length) {
    return (
      <Empty title="Nothing saved yet">
        <span>Super likes and movies you save show up here, with your past matches.</span>
      </Empty>
    );
  }
  return (
    <>
      {items.length ? (
        <>
          <h2 className="when">Saved for later</h2>
          <ul className="lst">
            {items.map((i) => (
              <MovieRow
                key={i.movie.id}
                movie={i.movie}
                icon={i.source === "superlike" ? <Liked superliked /> : undefined}
                percent={shown(i.movie.id, i.movie.match_percent)}
              />
            ))}
          </ul>
        </>
      ) : null}
      {past.length ? (
        <>
          <h2 className="when">Past matches</h2>
          <ul className="lst">
            {past.map((m) => (
              <MovieRow
                key={m.id}
                movie={m.movie}
                note={`${shortDate(m.matched_at)} · ${moodsText(m.moods)}`}
                percent={m.match_percent}
              />
            ))}
          </ul>
        </>
      ) : null}
    </>
  );
}

export default function Matches() {
  const laptop = useMedia(LAPTOP);
  const signedIn = useAuth((s) => !!s.user);
  const [tab, setTab] = useState<Tab>("tonight");
  const id = useId();
  const tabs = (
    <div
      className="seg"
      role="tablist"
      aria-label="Matches sections"
      style={laptop ? { width: 240 } : undefined}
    >
      {(["tonight", "saved"] as const).map((t) => (
        <button
          key={t}
          type="button"
          role="tab"
          id={`${id}-${t}`}
          aria-selected={tab === t}
          aria-controls={`${id}-panel`}
          tabIndex={tab === t ? 0 : -1}
          onClick={() => setTab(t)}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
              e.preventDefault();
              const next = t === "tonight" ? "saved" : "tonight";
              setTab(next);
              document.getElementById(`${id}-${next}`)?.focus();
            }
          }}
        >
          {t === "tonight" ? "Tonight" : "Saved"}
        </button>
      ))}
    </div>
  );
  const banner: ReactNode =
    !signedIn && tab === "tonight" ? (
      <div className="gbanner">
        <span>You&apos;re in guest mode. Sign in to keep these after you leave.</span>
        <button type="button" onClick={() => useUi.getState().openSignIn()}>
          Sign in
        </button>
      </div>
    ) : null;
  const panel = (
    <div role="tabpanel" id={`${id}-panel`} aria-labelledby={`${id}-${tab}`} className="mlist">
      {tab === "tonight" ? <Tonight /> : <Saved />}
    </div>
  );
  return (
    <Frame header={<LaptopHeader />}>
      <div
        className="page scroll"
        style={
          laptop ? { maxWidth: 900, margin: "0 auto", width: "100%", paddingTop: 30, gap: 14 } : { gap: 12 }
        }
      >
        <div className="bar phone-only">
          <Wordmark />
          <Who />
        </div>
        {laptop ? (
          <div style={{ display: "flex", alignItems: "center", gap: 20 }}>
            <h1 className="h" style={{ fontSize: 30 }}>
              Matches
            </h1>
            {tabs}
          </div>
        ) : (
          <>
            <h1 className="h" style={{ fontSize: 26, marginTop: 2 }}>
              Matches
            </h1>
            {tabs}
          </>
        )}
        {banner}
        {panel}
      </div>
    </Frame>
  );
}
