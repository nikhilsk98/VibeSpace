/** Page 3: the swipe deck. Phone: top bar, mood pill, deck, actions, tabs. Laptop: mood + services | deck | liked + meter. */
import { useQuery } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { Link, Navigate, useNavigate } from "react-router-dom";
import { CardTrailer } from "@/components/CardTrailer";
import { Deck } from "@/components/Deck";
import { Tutorial } from "@/components/Tutorial";
import { Icon } from "@/components/Icons";
import { Frame, LaptopHeader, Who, Wordmark } from "@/components/Layout";
import { MeterBar, MeterSheet } from "@/components/MeterSheet";
import { MeterRing } from "@/components/Ring";
import { Empty, ErrorState, Skeleton } from "@/components/States";
import { YearAvailability } from "@/components/MovieRow";
import { LAPTOP, useMedia } from "@/hooks/useMedia";
import { useSwipeController } from "@/hooks/useSwipe";
import { feelingLabel, moodLabel, moodsText } from "@/lib/moods";
import { preloadDeckRoutes, whenIdle } from "@/pages/preload";
import { getApi } from "@/services";
import { retry, useDeck } from "@/store/deck";
import { meterView } from "@/lib/meter";
import { useSession, type SwipeRecord } from "@/store/session";
import { useSettings } from "@/store/settings";

function MeterButton({ percent, onClick }: { percent: number; onClick: () => void }) {
  return (
    <button
      type="button"
      className="meter"
      onClick={onClick}
      aria-label={`Match ${percent}%, open the match meter`}
    >
      <MeterRing percent={percent} />
      Match <b>{percent}%</b>
    </button>
  );
}

function liked(swipes: readonly SwipeRecord[]): SwipeRecord[] {
  return swipes.filter((s) => s.action === "like" || s.action === "superlike").reverse();
}

function DeckEmpty() {
  const loading = useDeck((s) => s.loading);
  const error = useDeck((s) => s.error);
  if (error) return <ErrorState title="Something went wrong" message={error} onRetry={() => void retry()} />;
  if (loading) return <Skeleton className="mcard" />;
  return (
    <Empty title="That's every movie for this mood">
      <span>Try another mood, or reveal your match.</span>
      <Link to="/mood" className="ghost2">
        Change mood
      </Link>
    </Empty>
  );
}

function LikedList({ swipes }: { swipes: SwipeRecord[] }) {
  const list = liked(swipes).slice(0, 5);
  if (!list.length) return <p style={{ color: "var(--muted-text)" }}>Movies you like show up here.</p>;
  return (
    <div className="lst">
      {list.map((s) => (
        <Link key={s.id} to={`/movie/${s.id}-${s.card.slug}`} className="it">
          <span className="ps">
            {s.card.poster_url ? <img src={s.card.poster_url} alt="" loading="lazy" /> : null}
          </span>
          <div>
            <strong>{s.card.title}</strong>
            <small>
              <YearAvailability movie={s.card} />
            </small>
          </div>
          <span
            style={{ color: s.action === "superlike" ? "var(--second)" : "var(--main)", display: "flex" }}
          >
            <Icon name={s.action === "superlike" ? "star" : "heart"} filled className="k" />
            <span className="sr-only">{s.action === "superlike" ? "Super liked" : "Liked"}</span>
          </span>
          <em>{s.card.match_percent}%</em>
        </Link>
      ))}
    </div>
  );
}

export default function Swipe() {
  const laptop = useMedia(LAPTOP);
  const navigate = useNavigate();
  const { onSwipe, onUndo, onOpen } = useSwipeController();
  useEffect(() => whenIdle(() => void preloadDeckRoutes()), []);
  const cards = useDeck((s) => s.cards);
  const apiMeter = useDeck((s) => s.meter);
  const moods = useSession((s) => s.moods);
  const feeling = useSession((s) => s.feeling);
  const swipes = useSession((s) => s.swipes);
  const myServices = useSettings((s) => s.services);
  const [meterOpen, setMeterOpen] = useState(false);
  const tutorialSeen = useSettings((s) => s.tutorialSeen);
  const setTutorialSeen = useSettings((s) => s.setTutorialSeen);
  const services = useQuery({
    queryKey: ["services"],
    queryFn: () => getApi().services(),
    staleTime: 3_600_000,
  });

  if (!moods.length) return <Navigate to="/mood" replace />;

  const meter = meterView(swipes, apiMeter);
  const percent = meter.percent;
  const shortlist = liked(swipes).length;
  const reveal = () => {
    setMeterOpen(false);
    navigate("/match");
  };
  const deck = (
    <Deck
      cards={cards}
      onSwipe={onSwipe}
      onOpen={onOpen}
      onUndo={onUndo}
      canUndo={swipes.length > 0}
      media={(c) => <CardTrailer card={c} />}
      empty={<DeckEmpty />}
    />
  );
  const sheet = (
    <>
      {meterOpen ? (
        <MeterSheet
          percent={percent}
          reason={meter.reason}
          server={meter.server}
          onReveal={reveal}
          onClose={() => setMeterOpen(false)}
        />
      ) : null}
      {tutorialSeen ? null : <Tutorial onDone={() => setTutorialSeen(true)} />}
    </>
  );

  if (laptop) {
    const mine = (services.data?.providers ?? []).filter((s) => myServices.includes(s.id));
    return (
      <Frame
        header={
          <LaptopHeader
            right={
              <>
                <MeterButton percent={percent} onClick={() => setMeterOpen(true)} />
                <Who />
              </>
            }
          />
        }
      >
        <div className="lbd">
          <aside style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <section className="lp" aria-label="Your mood">
              <h2>Tonight you want to feel</h2>
              <div className="lchips">
                {moods.map((m) => (
                  <span key={m}>{moodLabel(m)}</span>
                ))}
              </div>
              {feeling ? (
                <p style={{ color: "var(--muted-text)" }}>Right now: {feelingLabel(feeling).toLowerCase()}</p>
              ) : null}
              <Link
                to="/mood"
                className="ghost2"
                style={{ borderColor: "var(--main)", color: "var(--main)" }}
              >
                Change mood
              </Link>
            </section>
            <section className="lp" aria-label="Your services">
              <h2>Your services</h2>
              {mine.length ? (
                <div className="prov">
                  {mine.map((s) => (
                    <span key={s.id} className="mine">
                      {s.name}
                    </span>
                  ))}
                </div>
              ) : null}
              <p style={{ fontSize: 12, color: "var(--muted-text)" }}>
                {mine.length ? "Change them in " : "Add yours in "}
                <Link to="/profile" style={{ color: "inherit" }}>
                  Profile
                </Link>
                .
              </p>
            </section>
          </aside>
          <section style={{ display: "flex", flexDirection: "column", gap: 12 }} aria-label="Deck">
            {deck}
            <p className="keys2" aria-hidden="true">
              <span>
                <kbd>←</kbd> Pass
              </span>
              <span>
                <kbd>→</kbd> Like
              </span>
              <span>
                <kbd>↑</kbd> Super like
              </span>
              <span>
                <kbd>↓</kbd> Seen it
              </span>
              <span>
                <kbd>Enter</kbd> Details
              </span>
            </p>
          </section>
          <aside style={{ display: "flex", flexDirection: "column", gap: 14 }}>
            <section className="lp" aria-label="You liked tonight">
              <h2>You liked tonight</h2>
              <LikedList swipes={swipes} />
            </section>
            <section className="lp" aria-label="Match meter">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline" }}>
                <h2>Match meter</h2>
                <b style={{ color: "var(--main)", fontSize: 16 }}>{percent}%</b>
              </div>
              <MeterBar percent={percent} />
              <p style={{ fontSize: 12.5, color: "var(--muted-text)" }}>
                Your match appears at 75%. Swipe as long as you like.
              </p>
              <button type="button" className="cta" onClick={reveal} disabled={!shortlist}>
                Reveal my match now
              </button>
            </section>
          </aside>
        </div>
        {sheet}
      </Frame>
    );
  }

  return (
    <Frame>
      <div className="page" style={{ padding: "18px 22px 0", gap: 10 }}>
        <div className="bar">
          <Wordmark mark />
          <span style={{ marginLeft: "auto", marginRight: 8 }}>
            <MeterButton percent={percent} onClick={() => setMeterOpen(true)} />
          </span>
          <Link
            to="/matches"
            className="ib"
            aria-label={`Shortlist, ${shortlist === 0 ? "no movies" : shortlist === 1 ? "1 movie" : `${shortlist} movies`}`}
          >
            <Icon name="bookmark" />
            {shortlist ? <span className="badge">{shortlist}</span> : null}
          </Link>
        </div>
        <Link to="/mood" className="moodpill">
          <span>{moodsText(moods)}</span> <em>Change</em> <span className="sr-only">mood</span>
        </Link>
        {deck}
      </div>
      {sheet}
    </Frame>
  );
}
