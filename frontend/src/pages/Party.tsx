/**
 * Watch party room: the join screen (no token for this code on this device yet), else the code + invite link, the
 * members, and a shared deck. The party state is polled every 2.5 s while the tab is visible; when the group match is
 * set (by the host's reveal) everyone moves to the match screen once.
 */
import { useCallback, useEffect, useRef, useState } from "react";
import { useNavigate, useParams } from "react-router-dom";
import { ApiError } from "@/api/client";
import { namesText, partyApi, partyErrorText, type PartyCard, type PartyState } from "@/api/party";
import type { Card } from "@/api/types";
import { CardTrailer } from "@/components/CardTrailer";
import { Deck } from "@/components/Deck";
import { Frame, LaptopHeader, Wordmark } from "@/components/Layout";
import { Empty, ErrorState, Skeleton } from "@/components/States";
import { moodsText } from "@/lib/moods";
import { NameForm } from "@/pages/PartyNew";
import { usePartyStore } from "@/store/party";
import type { Action } from "@/store/session";
import { useUi } from "@/store/ui";

export const POLL_MS = 2500;
const REFILL_AT = 4;

function JoinParty({ code }: { code: string }) {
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

function Room({ code, token }: { code: string; token: string }) {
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
  const dealt = useRef<number[]>([]);
  const queued = useRef<number[]>([]);
  useEffect(() => {
    queued.current = cards.map((c) => c.id);
  }, [cards]);
  const fetching = useRef(false);

  const onState = useCallback(
    (p: PartyState) => {
      setParty(p);
      setError(null);
      if (p.status !== "matched" || !p.match) return;
      const shown = usePartyStore.getState().parties[code]?.shownMatch;
      if (shown === p.match.movie.id) return;
      markShown(code, p.match.movie.id);
      navigate(`/party/${encodeURIComponent(code)}/match`);
    },
    [code, markShown, navigate],
  );

  const onFail = useCallback(
    (e: unknown) => {
      if (e instanceof ApiError && e.status === 401) {
        leave(code); // the token is no longer valid here: back to the join screen
        return;
      }
      setError(e instanceof Error ? e.message : "Something went wrong");
    },
    [code, leave],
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
      const fresh = res.cards.filter((c) => !dealt.current.includes(c.id));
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
      setCards((cs) => cs.filter((c) => c.id !== card.id));
      partyApi.swipe(code, token, card.id, action).then((r) => onState(r.party), onFail);
    },
    [code, token, onState, onFail],
  );

  const reveal = async () => {
    setRevealing(true);
    try {
      const r = await partyApi.reveal(code, token);
      onState(r.party);
    } catch (e) {
      if (e instanceof ApiError && e.status === 404) showToast("Like a few movies first");
      else if (e instanceof ApiError && e.status === 403)
        showToast("Only the host can reveal the group pick");
      else onFail(e);
    } finally {
      setRevealing(false);
    }
  };

  const copy = async () => {
    const link = `${window.location.origin}/party/${encodeURIComponent(code)}`;
    try {
      await navigator.clipboard.writeText(link);
      showToast("Invite link copied");
    } catch {
      showToast(link);
    }
  };

  const likedBy = new Map(cards.map((c) => [c.id, c.liked_by ?? []]));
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
      {party ? (
        <>
          <p className="moodpill" style={{ margin: 0 }}>
            <span>{moodsText(party.moods)}</span>
          </p>
          <Members party={party} />
        </>
      ) : null}
      <Deck
        cards={cards}
        onSwipe={onSwipe}
        onOpen={() => undefined}
        onUndo={() => undefined}
        canUndo={false}
        media={(c) => {
          const names = likedBy.get(c.id) ?? [];
          return (
            <>
              <CardTrailer card={c} />
              {names.length ? (
                <span className="likedby" data-testid="liked-by">
                  ♥ {namesText(names)} liked this
                </span>
              ) : null}
            </>
          );
        }}
        empty={empty}
      />
      {cards.length && host ? <div style={{ paddingBottom: 12 }}>{revealButton}</div> : null}
    </div>
  );
}

export default function Party() {
  const { code = "" } = useParams();
  const token = usePartyStore((s) => s.parties[code]?.token);
  return (
    <Frame tabs={false} header={<LaptopHeader />}>
      {token ? <Room key={code} code={code} token={token} /> : <JoinParty code={code} />}
    </Frame>
  );
}
