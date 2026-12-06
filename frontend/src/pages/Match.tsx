/**
 * Page 6: "It's a movie match". The mood bubble and the movie bubble slide together, the score counts up below them,
 * then one line on why, where it streams, the full trailer and "Keep swiping". Share sits top right; "Replay the reveal"
 * plays the moment again (phones only, and hidden with reduced motion, where nothing moves). On laptops where to
 * watch is a highlighted card with the services' logos: going there and pressing play is the next step.
 */
import { useQuery } from "@tanstack/react-query";
import { motion } from "framer-motion";
import { useEffect, useRef, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import type { MatchResponse, Provider } from "@/api/types";
import { AvailabilityLine } from "@/components/AvailabilityLine";
import { Icon, PlayIcon } from "@/components/Icons";
import { LaptopHeader, Wordmark } from "@/components/Layout";
import { ErrorState, Skeleton } from "@/components/States";
import { LAPTOP, REDUCED_MOTION, useMedia } from "@/hooks/useMedia";
import { moviePath } from "@/lib/format";
import { moodsText } from "@/lib/moods";
import { shareLink, shareToast } from "@/lib/share";
import { youtubeWatchUrl } from "@/lib/youtube";
import { getApi } from "@/services";
import { useAuth } from "@/store/auth";
import { sessionState, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";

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
  const [round, setRound] = useState(0);
  const navigate = useNavigate();
  const signedIn = useAuth((s) => !!s.user);
  const stored = useSession((s) => s.match);
  const swipes = useSession((s) => s.swipes);
  const moods = useSession((s) => s.moods);
  const services = useSettings((s) => s.services);
  const likes = likesOf(swipes);
  const fresh =
    stored && (stored.likes ?? likes) === likes && moods.join() === stored.moods.join() ? stored : null;

  const query = useQuery({
    queryKey: ["match", useSession.getState().sessionId, likes, moods.join(), services.join()],
    enabled: !fresh,
    retry: 1,
    queryFn: async () => {
      const s = useSession.getState();
      const result = await getApi().match(sessionState(s, services));
      s.setMatch({ result, moods: [...s.moods], at: Date.now(), likes: likesOf(s.swipes) });
      return result;
    },
  });
  const result = fresh?.result ?? query.data ?? null;

  // remember a signed-in person's match (once per result)
  const saved = useRef<string | null>(null);
  useEffect(() => {
    if (!signedIn || !result) return;
    const id = `${result.movie.id}:${result.match_percent}`;
    if (saved.current === id) return;
    saved.current = id;
    const s = useSession.getState();
    void getApi()
      .addMatch({
        movie_id: result.movie.id,
        moods: s.moods.length ? s.moods : ["cozy"],
        feeling: s.feeling,
        match_percent: result.match_percent,
      })
      .catch(() => undefined);
  }, [signedIn, result]);

  const close = () => navigate("/swipe");
  const share = async () => {
    if (!result) return;
    const s = useSession.getState();
    try {
      const { url } = await getApi().share({
        movie_id: result.movie.id,
        moods: s.moods.length ? s.moods : ["cozy"],
        match_percent: result.match_percent,
      });
      const outcome = await shareLink(
        {
          title: `${result.movie.title} on VibeSpace`,
          text: `My movie match tonight: ${result.movie.title} (${result.match_percent}%).`,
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
  const sizes = laptop ? { box: [380, 210], bub: 184 } : { box: [290, 164], bub: 142 };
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
          key={round}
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
            aria-label={`${result.match_percent}% match`}
            role="img"
          >
            <CountUp to={result.match_percent} delay={700} reduce={reduce} />
          </motion.div>
        </div>
        <p className="why6" style={{ fontSize: laptop ? 16 : 13.5, maxWidth: laptop ? "46ch" : undefined }}>
          {result.why.text}
        </p>
        {laptop ? (
          <WatchCard result={result} />
        ) : (
          <p className="av6" style={{ fontSize: 12 }}>
            <AvailabilityLine result={result} />
          </p>
        )}
        {reduce || laptop ? null : (
          <button type="button" className="replay" onClick={() => setRound((r) => r + 1)}>
            Replay the reveal
          </button>
        )}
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
  const buttons = (
    <div
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 6,
        alignItems: "center",
        width: laptop ? 320 : "100%",
      }}
    >
      {result && trailer ? (
        <a
          className="cta"
          href={youtubeWatchUrl(trailer.youtube_key)}
          target="_blank"
          rel="noreferrer noopener"
        >
          <PlayIcon />
          Watch full trailer
        </a>
      ) : result ? (
        <Link className="cta" to={moviePath(result.movie)}>
          See the details
        </Link>
      ) : null}
      <button type="button" className="s5later" onClick={close}>
        Keep swiping
      </button>
    </div>
  );

  if (laptop) {
    return (
      <div className="shell">
        <LaptopHeader right={actions} />
        <main id="main" className="m6" style={{ padding: "56px 28px 64px", alignItems: "center", gap: 24 }}>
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
        <div style={{ margin: "auto 0", display: "flex", flexDirection: "column", gap: 22 }}>
          <h1>It&apos;s a movie match</h1>
          {body}
        </div>
        {buttons}
      </main>
    </div>
  );
}
