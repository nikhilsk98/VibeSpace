/**
 * Page 6: "It's a movie match". The mood bubble and the movie bubble slide together, the score counts up below them,
 * then one line on why and where to watch (a highlighted card with the services' logos). Then "Will you watch it
 * tonight?": yes, or the other two top picks (one can be picked instead); then what next: keep swiping with the same
 * mood (a new round), a different mood, or done for tonight. Share sits top right.
 */
import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { Card, MatchResponse, Provider } from "@/api/types";
import { AvailabilityLine } from "@/components/AvailabilityLine";
import { Icon } from "@/components/Icons";
import { LaptopHeader, Wordmark } from "@/components/Layout";
import { MovieRow } from "@/components/MovieRow";
import { ErrorState, Skeleton } from "@/components/States";
import { LAPTOP, REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { cleanMatch, matchExcluded } from "@/lib/exclude";
import { moviePath } from "@/lib/format";
import { moodsText } from "@/lib/moods";
import { shareLink, shareToast } from "@/lib/share";
import { youtubeWatchUrl } from "@/lib/youtube";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { sessionState, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

/** When a match was computed (kept outside the component: reading the clock is not render work). */
function stamp(): number {
  return Date.now();
}

function likesOf(swipes: readonly { action: string }[]): number {
  return swipes.filter((s) => s.action === "like" || s.action === "superlike").length;
}

function CountUp({ to, delay, reduce }: { to: number; delay: number; reduce: boolean }) {
  const [value, setValue] = useState(reduce ? to : 0);
  useEffect(() => {
    if (reduce) return;
    let timer = 0;
    const start = window.setTimeout(() => {
      timer = window.setInterval(() => {
        setValue((v) => {
          const next = Math.min(to, v + 4);
          if (next >= to) window.clearInterval(timer);
          return next;
        });
      }, 28);
    }, delay);
    return () => {
      window.clearTimeout(start);
      window.clearInterval(timer);
    };
  }, [to, delay, reduce]);
  return <>{reduce ? to : value}%</>;
}

const SHORT_LAPTOP = "(min-width: 900px) and (max-height: 899.98px)";

/** The services to show: streaming first (the person's own services first), else rent, else buy. */
function watchOptions(result: MatchResponse): Provider[] {
  const { stream, rent, buy } = result.movie.providers;
  const list = stream.length ? stream : rent.length ? rent : buy;
  return [...list].sort((a, b) => Number(b.is_user_service) - Number(a.is_user_service)).slice(0, 4);
}

function WatchCard({ result }: { result: MatchResponse }) {
  const options = watchOptions(result);
  return (
    <section className="w6" aria-labelledby="w6-title">
      <h2 id="w6-title">Where to watch</h2>
      {options.length ? (
        <ul className="lgs" aria-label="Services">
          {options.map((p) => (
            <li key={p.id} className={`lgt${p.is_user_service ? " mine" : ""}`}>
              <b>{p.logo_url ? <img src={p.logo_url} alt="" loading="lazy" /> : p.short_name}</b>
              {p.name}
              {p.is_user_service ? <span className="sr-only"> (your service)</span> : null}
            </li>
          ))}
        </ul>
      ) : null}
      <p>
        <AvailabilityLine result={result} />
      </p>
    </section>
  );
}

export default function Match() {
  const laptop = useMedia(LAPTOP);
  const reduce = useMedia(REDUCED_MOTION);
  // shorter laptop screens (768-800px tall): smaller circles and less space, so the question stays in view
  const short = useMedia(SHORT_LAPTOP);
  const navigate = useNavigate();
  const signedIn = useAuth((s) => !!s.user);
  const stored = useSession((s) => s.match);
  const swipes = useSession((s) => s.swipes);
  const moods = useSession((s) => s.moods);
  const seen = useSession((s) => s.seen);
  const services = useSettings((s) => s.services);
  const likes = likesOf(swipes);
  const excluded = matchExcluded({ swipes, seen });
  const fresh =
    stored &&
    (stored.likes ?? likes) === likes &&
    moods.join() === stored.moods.join() &&
    cleanMatch(stored.result, excluded)
      ? stored
      : null;

  const query = useQuery({
    queryKey: ["match", useSession.getState().sessionId, likes, moods.join(), services.join(), excluded.size],
    enabled: !fresh,
    retry: 1,
    queryFn: async () => {
      const s = useSession.getState();
      const result = await getApi().match(sessionState(s, services));
      s.setMatch({ result, moods: [...s.moods], at: stamp(), likes: likesOf(s.swipes) });
      return result;
    },
  });
  const raw = fresh?.result ?? query.data ?? null;
  const result = raw ? cleanMatch(raw, excluded) : null;
  const [step, setStep] = useState<"ask" | "yes" | "others">("ask");
  // the live % the server computed from tonight's whole session at reveal (what the "why" sentence explains), not
  // the lower % the card was dealt with before the likes; from now on every screen shows this one for the match
  const matchPercent = result ? result.match_percent : 0;

  // remember a signed-in person's match (once per result)
  const saved = useRef<string | null>(null);
  useEffect(() => {
    if (!signedIn || !result) return;
    const id = `${result.movie.id}:${matchPercent}`;
    if (saved.current === id) return;
    saved.current = id;
    const s = useSession.getState();
    void getApi()
      .addMatch({
        movie_id: result.movie.id,
        moods: s.moods.length ? s.moods : ["cozy"],
        feeling: s.feeling,
        match_percent: matchPercent,
      })
      .catch(() => undefined);
  }, [signedIn, result, matchPercent]);

  const close = () => navigate("/swipe");
  const share = async () => {
    if (!result) return;
    const s = useSession.getState();
    try {
      const { url } = await getApi().share({
        movie_id: result.movie.id,
        moods: s.moods.length ? s.moods : ["cozy"],
        match_percent: matchPercent,
      });
      const outcome = await shareLink(
        {
          title: `${result.movie.title} on VibeSpace`,
          text: `My movie match tonight: ${result.movie.title} (${matchPercent}%).`,
          url,
        },
        !laptop,
      );
      const note = shareToast(outcome);
      if (note) useUi.getState().showToast(note);
    } catch {
      useUi.getState().showToast("Couldn't share. Try again.");
    }
  };

  const actions = (
    <span style={{ display: "flex", gap: 8, marginLeft: laptop ? "auto" : undefined }}>
      <button
        type="button"
        className="x6"
        aria-label="Share match"
        onClick={() => void share()}
        disabled={!result}
      >
        <Icon name="share" />
      </button>
      <button type="button" className="x6" aria-label="Close" onClick={close}>
        <Icon name="x" />
      </button>
    </span>
  );

  const moodLine = moodsText(fresh?.moods ?? moods);
  const sizes = laptop
    ? short
      ? { box: [320, 176], bub: 154 }
      : { box: [380, 210], bub: 184 }
    : { box: [290, 164], bub: 142 };
  const slide = (from: number) =>
    reduce
      ? { initial: false as const }
      : {
          initial: { x: from, rotate: from / 5, opacity: 0 },
          animate: { x: 0, rotate: 0, opacity: 1 },
          transition: { duration: 0.7, ease: [0.2, 0.8, 0.3, 1] as [number, number, number, number] },
        };

  let body: ReactNode;
  if (result) {
    body = (
      <>
        <div
          className="coll"
          style={{ width: sizes.box[0], height: sizes.box[1] }}
          data-testid="match-reveal"
        >
          <motion.div className="bub you" {...slide(-150)}>
            Your mood<b>{moodLine}</b>
          </motion.div>
          <motion.div className="bub mov" {...slide(150)}>
            <Link to={moviePath(result.movie)} className="contents">
              <b>{result.movie.title}</b> {result.movie.year ?? ""} <span className="sr-only">details</span>
            </Link>
          </motion.div>
          <motion.div
            className="pct6"
            style={{ x: "-50%" }}
            initial={reduce ? false : { scale: 0.3, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ delay: reduce ? 0 : 0.6, duration: 0.35 }}
            aria-label={`${matchPercent}% match`}
            role="img"
          >
            <CountUp to={matchPercent} delay={700} reduce={reduce} />
          </motion.div>
        </div>
        <p className="why6" style={{ fontSize: laptop ? 16 : 13.5, maxWidth: laptop ? "46ch" : undefined }}>
          {result.why.text}
        </p>
        <WatchCard result={result} />
      </>
    );
  } else if (query.isError) {
    body = (
      <ErrorState
        title="We couldn't find your match"
        message="Check your connection and try again."
        onRetry={() => void query.refetch()}
      />
    );
  } else {
    body = (
      <div className="coll" style={{ width: sizes.box[0], height: sizes.box[1] }} aria-busy="true">
        <Skeleton className="bub you" style={{ width: sizes.bub, height: sizes.bub }} />
        <Skeleton className="bub mov" style={{ width: sizes.bub, height: sizes.bub }} />
      </div>
    );
  }

  const trailer = result?.movie.trailer;
  // after the match: watch it, or see the other top picks; then what next (a new round, a new mood, or done)
  const s = useSession.getState;
  const next = (where: "/swipe" | "/mood" | "/") => {
    s().newRound();
    if (where === "/") useUi.getState().showToast("Enjoy the movie! Tonight's match is in Matches.");
    navigate(where);
  };
  const pick = (c: Card) => {
    const stored = s().match;
    if (!stored) return;
    s().setMatch({
      ...stored,
      result: {
        ...stored.result,
        movie: c,
        match_percent: c.match_percent,
        availability_text: c.availability_summary.charAt(0).toUpperCase() + c.availability_summary.slice(1),
        runners_up: [stored.result.movie, ...stored.result.runners_up.filter((r) => r.id !== c.id)],
        why: { ...stored.result.why, text: "Your pick from tonight's top picks.", related_titles: [] },
      },
    });
    setStep("yes");
  };
  const whatNext = (title: string) => (
    <section className="next6" aria-labelledby="next6-title">
      <h2 id="next6-title">{title}</h2>
      <div className="opts6">
        <button type="button" className="ghost2" onClick={() => next("/swipe")}>
          Keep swiping <small>same mood</small>
        </button>
        <button type="button" className="ghost2" onClick={() => next("/mood")}>
          Different mood <small>pick again</small>
        </button>
        <button type="button" className="ghost2" onClick={() => next("/")}>
          Done for tonight <small>end the session</small>
        </button>
      </div>
    </section>
  );
  const others = result?.runners_up.slice(0, 2) ?? [];
  let buttons: ReactNode = null;
  if (result && step === "ask") {
    buttons = (
      <section className="next6" aria-labelledby="ask6-title">
        <h2 id="ask6-title">Will you watch it tonight?</h2>
        <div className="row6">
          <button type="button" className="cta" onClick={() => setStep("yes")}>
            Yes, let&apos;s watch it
          </button>
          {others.length ? (
            <button
              type="button"
              className="ghost2"
              aria-label="Show me other picks"
              onClick={() => setStep("others")}
            >
              {/* small phones get the short label so it stays on one line */}
              <span className="long6">Show me other picks</span>
              <span className="short6">Other picks</span>
            </button>
          ) : null}
        </div>
        {trailer ? (
          <a
            className="link"
            href={youtubeWatchUrl(trailer.youtube_key)}
            target="_blank"
            rel="noreferrer noopener"
          >
            Not sure? Watch the full trailer
          </a>
        ) : null}
      </section>
    );
  } else if (result && step === "yes") {
    buttons = (
      <>
        <p className="enjoy6" role="status">
          Enjoy <b>{result.movie.title}</b>! It&apos;s saved in Matches.
        </p>
        {whatNext("What next?")}
      </>
    );
  } else if (result && step === "others") {
    buttons = (
      <>
        <section className="next6" aria-labelledby="others6-title">
          <h2 id="others6-title">Tonight&apos;s other top picks</h2>
          <ul className="lst others6">
            {others.map((c) => (
              <MovieRow
                key={c.id}
                movie={c}
                percent={c.match_percent}
                action={
                  <button
                    type="button"
                    className="ghost2 rate"
                    aria-label={`Watch this one: ${c.title}`}
                    onClick={() => pick(c)}
                  >
                    Watch this
                  </button>
                }
              />
            ))}
          </ul>
        </section>
        {whatNext("None of these?")}
      </>
    );
  } else if (!result) {
    buttons = (
      <button type="button" className="s5later" onClick={close}>
        Keep swiping
      </button>
    );
  }

  if (laptop) {
    return (
      <div className="shell">
        <LaptopHeader right={actions} />
        <main
          id="main"
          className="m6"
          style={{
            padding: short ? "26px 28px 32px" : "56px 28px 64px",
            alignItems: "center",
            gap: short ? 14 : 24,
          }}
        >
          <h1>It&apos;s a movie match</h1>
          {body}
          {buttons}
        </main>
      </div>
    );
  }
  return (
    <div className="shell">
      <main id="main" className="page m6" style={{ padding: "18px 22px 20px" }}>
        <div className="bar">
          <Wordmark />
          {actions}
        </div>
        <div className="m6body">
          <h1>It&apos;s a movie match</h1>
          {body}
        </div>
        {buttons}
      </main>
    </div>
  );
}
