/**
 * Watch party room: the join screen (no token for this code on this device yet), else the code + invite link, the
 * members, and a shared deck. The party state is polled every 2.5 s while the tab is visible; when the group match is
 * set (by the host's reveal) everyone moves to the match screen once.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import type { DetailsState } from "@/hooks/useSwipe";
import { ApiError } from "@/api/client";
import {
  hostErrorText,
  inviteLink,
  isClosed,
  isGone,
  leaveParty,
  normCode,
  matchKey,
  namesText,
  partyApi,
  partyErrorText,
  type PartyCard,
  type PartyState,
  type PartyVote,
} from "@/api/party";
import type { Card } from "@/api/types";
import { CardTrailer } from "@/components/CardTrailer";
import { Deck } from "@/components/Deck";
import { Frame, LaptopHeader, Wordmark } from "@/components/Layout";
import { EndParty, InviteQr, PartyClosed } from "@/components/PartyBits";
import { Empty, ErrorState, Skeleton } from "@/components/States";
import { moodsText } from "@/lib/moods";
import { NameForm } from "@/pages/PartyNew";
import { usePartyStore } from "@/store/party";
import type { Action } from "@/store/session";
import { useUi } from "@/store/ui";

export const POLL_MS = 2500;
/** The party card whose details were opened: it goes back on top when the deck is dealt again on return. */
let resume: { code: string; card: PartyCard } | null = null;
const REFILL_AT = 4;

function JoinParty({ code, onClosed }: { code: string; onClosed: () => void }) {
  const join = usePartyStore((s) => s.join);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const send = async (name: string) => {
    setBusy(true);
    setError(null);
    try {
      const res = await partyApi.join(code, name);
      join(code, res.token, res.member_id);
    } catch (e) {
      if (isClosed(e)) {
        onClosed();
        return;
      }
      setError(partyErrorText(e));
      setBusy(false);
    }
  };
  return (
    <div className="page party" style={{ gap: 14 }}>
      <div className="bar phone-only">
        <Wordmark />
      </div>
      <h1 className="h" style={{ fontSize: 27, marginTop: 18 }}>
        Join {code}
      </h1>
      <p style={{ margin: 0, color: "var(--muted-text)" }}>Swipe together: the movie everyone likes wins.</p>
      <NameForm submit="Join party" busy={busy} error={error} onSubmit={(n) => void send(n)} />
    </div>
  );
}

function Members({ party }: { party: PartyState }) {
  return (
    <ul className="pmembers" aria-label="Members">
      {party.members.map((m) => (
        <li key={m.id} className={m.is_you ? "you" : undefined}>
          <b>{m.name}</b>
          {m.is_host ? <span className="host">Host</span> : null}
          {m.is_you ? <em>you</em> : null}
          <small>
            {m.swipes} {m.swipes === 1 ? "swipe" : "swipes"}
          </small>
        </li>
      ))}
    </ul>
  );
}

function Voting({
  vote,
  busy,
  onVote,
  onFinish,
}: {
  vote: PartyVote;
  busy: boolean;
  onVote: (movieId: number) => void;
  /** host only */
  onFinish?: () => void;
}) {
  return (
    <section className="pvote" aria-label="Quick vote">
      <h2>Quick vote: pick one</h2>
      <p role="status">
        {vote.votes_cast} of {vote.members_total} voted
      </p>
      <ul>
        {vote.options.slice(0, 3).map((o) => {
          const mine = vote.your_vote === o.movie.id;
          return (
            <li key={o.movie.id}>
              <button
                type="button"
                className={mine ? "on" : undefined}
                aria-pressed={mine}
                disabled={busy}
                onClick={() => onVote(o.movie.id)}
              >
                {o.movie.poster_url ? <img src={o.movie.poster_url} alt="" /> : <span className="ps" />}
                <b>{o.movie.title}</b>
                <small>{o.movie.year ?? ""}</small>
                <em>{o.group_percent}%</em>
              </button>
            </li>
          );
        })}
      </ul>
      {onFinish ? (
        <button type="button" className="ghost2" disabled={busy || vote.votes_cast < 1} onClick={onFinish}>
          Finish vote now
        </button>
      ) : null}
    </section>
  );
}

function Room({
  code,
  token,
  onClosed,
}: {
  code: string;
  token: string;
  onClosed: (host: boolean, expired?: boolean) => void;
}) {
  const navigate = useNavigate();
  const leave = usePartyStore((s) => s.leave);
  const markShown = usePartyStore((s) => s.markShown);
  const showToast = useUi((s) => s.showToast);
  const [party, setParty] = useState<PartyState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cards, setCards] = useState<PartyCard[]>([]);
  const [loading, setLoading] = useState(false);
  const [done, setDone] = useState(false);
  const [revealing, setRevealing] = useState(false);
  const [gapHidden, setGapHidden] = useState(false);
  const dealt = useRef<number[]>([]);
  // the cards swiped here, newest last: undo puts the last one back on top
  const [swiped, setSwiped] = useState<PartyCard[]>([]);
  const queued = useRef<number[]>([]);
  useEffect(() => {
    queued.current = cards.map((c) => c.id);
  }, [cards]);
  const fetching = useRef(false);

  const onState = useCallback(
    (p: PartyState, force = false) => {
      if (p.status === "closed") {
        onClosed(p.members.some((m) => m.is_you && m.is_host));
        return;
      }
      setParty(p);
      setError(null);
      if (p.status !== "matched" || !p.match) return;
      const key = matchKey(p.match);
      if (!force && usePartyStore.getState().parties[code]?.shownMatch === key) return;
      markShown(code, key);
      navigate(`/party/${encodeURIComponent(code)}/match`);
    },
    [code, markShown, navigate, onClosed],
  );

  const onFail = useCallback(
    (e: unknown) => {
      if (e instanceof ApiError && e.status === 401) {
        leave(code); // the token is no longer valid here: back to the join screen
        return;
      }
      if (isClosed(e) || isGone(e)) {
        onClosed(false, isGone(e)); // ended by the host, or expired / unknown on the server
        return;
      }
      setError(e instanceof Error ? e.message : "Something went wrong");
    },
    [code, leave, onClosed],
  );

  // poll the party state while the tab is visible
  useEffect(() => {
    let stop = false;
    let timer = 0;
    const tick = async () => {
      if (!document.hidden) {
        try {
          const p = await partyApi.get(code, token);
          if (!stop) onState(p);
        } catch (e) {
          if (!stop) onFail(e);
        }
      }
      if (!stop) timer = window.setTimeout(() => void tick(), POLL_MS);
    };
    void tick();
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [code, token, onState, onFail]);

  // deal and refill the deck
  const refill = useCallback(async () => {
    if (fetching.current) return;
    fetching.current = true;
    setLoading(true);
    try {
      const res = await partyApi.cards(code, token, queued.current.slice(0, 60));
      const back = resume?.code === code && !dealt.current.length ? resume.card : null;
      resume = null;
      const dealtNow = back ? [back, ...res.cards.filter((c) => c.id !== back.id)] : res.cards;
      const fresh = dealtNow.filter((c) => !dealt.current.includes(c.id));
      dealt.current = [...dealt.current, ...fresh.map((c) => c.id)];
      if (!fresh.length) setDone(true);
      setCards((cs) => [...cs, ...fresh]);
    } catch (e) {
      onFail(e);
    } finally {
      fetching.current = false;
      setLoading(false);
    }
  }, [code, token, onFail]);

  useEffect(() => {
    if (done || error || cards.length >= REFILL_AT) return;
    const t = window.setTimeout(() => void refill(), 0);
    return () => window.clearTimeout(t);
  }, [cards.length, done, error, refill]);

  const onSwipe = useCallback(
    (card: Card, action: Action) => {
      const done = cards.find((c) => c.id === card.id);
      setCards((cs) => cs.filter((c) => c.id !== card.id));
      if (done) setSwiped((h) => [...h.slice(-19), done]);
      partyApi.swipe(code, token, card.id, action).then((r) => onState(r.party), onFail);
    },
    [cards, code, token, onState, onFail],
  );

  const onUndo = useCallback(() => {
    partyApi.undo(code, token).then(
      (r) => {
        const back = swiped.find((c) => c.id === r.movie_id);
        setSwiped((h) => h.filter((c) => c.id !== r.movie_id));
        if (back) setCards((cs) => [back, ...cs.filter((c) => c.id !== back.id)]);
        onState(r.party);
      },
      (e: unknown) => {
        if (isClosed(e) || isGone(e) || (e instanceof ApiError && e.status === 401)) onFail(e);
        else showToast(e instanceof ApiError ? e.message : "Could not undo");
      },
    );
  }, [swiped, code, token, onState, onFail, showToast]);

  /** reveal, start a vote or vote: one at a time, the new state comes back */
  const act = async (run: () => Promise<{ party: PartyState }>, force = false) => {
    setRevealing(true);
    try {
      const r = await run();
      onState(r.party, force);
    } catch (e) {
      if (isClosed(e) || isGone(e) || (e instanceof ApiError && e.status === 401)) onFail(e);
      else showToast(hostErrorText(e));
    } finally {
      setRevealing(false);
    }
  };
  // an explicit reveal / finish always shows the match, even one this device saw before
  const reveal = () => act(() => partyApi.reveal(code, token), true);
  const finishVote = () => act(() => partyApi.finishVote(code, token), true);
  const startVote = () => act(() => partyApi.startVote(code, token));

  const copy = async () => {
    const link = inviteLink(code);
    try {
      await navigator.clipboard.writeText(link);
      showToast("Invite link copied");
    } catch {
      showToast(link);
    }
  };

  const byId = new Map(cards.map((c) => [c.id, c]));
  const me = party?.members.find((m) => m.is_you);
  const host = !!me?.is_host || (!!party && party.host_member_id === party.you);
  const anyLike = !!party?.members.some((m) => m.likes > 0);
  const revealButton = host ? (
    <button type="button" className="cta" disabled={!anyLike || revealing} onClick={() => void reveal()}>
      Reveal group pick
    </button>
  ) : null;

  const empty =
    error && !cards.length ? (
      <ErrorState
        title="Something went wrong"
        message={error}
        onRetry={() => {
          setError(null);
          setDone(false);
        }}
      />
    ) : loading || !party ? (
      <Skeleton className="mcard" />
    ) : (
      <Empty title="That's every movie for now">
        {host ? revealButton : <span>Waiting for the host to reveal</span>}
      </Empty>
    );
  const voting = party?.status === "voting" && party.vote ? party.vote : null;
  const suggest = !!party?.suggest_reveal && party.status === "open";

  return (
    <div className="page party" style={{ padding: "18px 22px 0", gap: 10 }}>
      <div className="pcode">
        <div>
          <small>Party code</small>
          <strong data-testid="party-code">{code}</strong>
        </div>
        <button type="button" className="ghost2" onClick={() => void copy()}>
          Copy invite link
        </button>
      </div>
      <div className="prow2">
        <InviteQr code={code} />
        {!party ? null : host ? (
          <EndParty code={code} token={token} onEnded={() => onClosed(true)} />
        ) : (
          <button
            type="button"
            className="textlink"
            onClick={() => void leaveParty(code, token, () => navigate("/mood"))}
          >
            Leave party
          </button>
        )}
      </div>
      {party ? (
        <>
          <p className="moodpill" style={{ margin: 0 }}>
            <span>{moodsText(party.moods)}</span>
          </p>
          <Members party={party} />
        </>
      ) : null}
      {party?.taste_gap === "far" && !gapHidden ? (
        <div className="gbanner" role="status">
          <span>Your tastes are pretty different tonight — we're mixing in movies in the middle.</span>
          <button type="button" aria-label="Dismiss" onClick={() => setGapHidden(true)}>
            ✕
          </button>
        </div>
      ) : null}
      {suggest && !voting ? (
        <section className="pprompt" aria-label="No perfect match yet">
          <h2>No perfect match yet</h2>
          {host ? (
            <div>
              <button type="button" className="cta" disabled={revealing} onClick={() => void reveal()}>
                Reveal best compromise
              </button>
              <button type="button" className="ghost2" disabled={revealing} onClick={() => void startVote()}>
                Start a quick vote
              </button>
            </div>
          ) : (
            <p>Waiting for the host…</p>
          )}
        </section>
      ) : null}
      {voting ? (
        <Voting
          vote={voting}
          busy={revealing}
          onVote={(id) => void act(() => partyApi.vote(code, token, id))}
          onFinish={host ? () => void finishVote() : undefined}
        />
      ) : (
        <Deck
          cards={cards}
          onSwipe={onSwipe}
          onOpen={(c) => {
            const pc = byId.get(c.id);
            resume = { code, card: pc ?? { ...c, liked_by: [], bridge: false } };
            navigate(`/movie/${c.id}-${c.slug}`, { state: { fromParty: code } satisfies DetailsState });
          }}
          onUndo={onUndo}
          canUndo={swiped.length > 0}
          className="party-deck"
          media={(c) => {
            const pc = byId.get(c.id);
            const names = pc?.liked_by ?? [];
            return (
              <>
                <CardTrailer card={c} />
                {names.length ? (
                  <span className="likedby" data-testid="liked-by">
                    ♥ {namesText(names)} liked this
                  </span>
                ) : pc?.bridge ? (
                  <span className="likedby bridge" data-testid="bridge">
                    ✨ Something for everyone
                  </span>
                ) : null}
              </>
            );
          }}
          empty={empty}
        />
      )}
      {!voting && !suggest && cards.length && host ? (
        <div style={{ paddingBottom: 12 }}>{revealButton}</div>
      ) : null}
    </div>
  );
}

export default function Party() {
  const code = normCode(useParams().code);
  const token = usePartyStore((s) => s.parties[code]?.token);
  const leave = usePartyStore((s) => s.leave);
  const [ended, setEnded] = useState<{ code: string; host: boolean; expired: boolean } | null>(null);
  const onClosed = useCallback(
    (host: boolean, expired = false) => {
      setEnded({ code, host, expired });
      leave(code);
    },
    [code, leave],
  );
  return (
    <Frame tabs={false} header={<LaptopHeader />}>
      {ended?.code === code ? (
        <PartyClosed host={ended.host} expired={ended.expired} />
      ) : token ? (
        <Room key={code} code={code} token={token} onClosed={onClosed} />
      ) : (
        <JoinParty code={code} onClosed={() => onClosed(false)} />
      )}
    </Frame>
  );
}
