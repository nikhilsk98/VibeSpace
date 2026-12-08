/** Watch party: "It's a group match!" with the group %, how each member swiped it, where to watch and the runners-up. */
import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ApiError } from "@/api/client";
import {
  hostErrorText,
  isClosed,
  isGone,
  leaveParty,
  matchKey,
  normCode,
  partyApi,
  type PartyMatch as GroupPick,
  type PartyState,
} from "@/api/party";
import { Frame, LaptopHeader, Wordmark } from "@/components/Layout";
import { EndParty, PartyClosed } from "@/components/PartyBits";
import { POLL_MS } from "@/pages/Party";
import { Empty, ErrorState, Skeleton } from "@/components/States";
import { moviePath, providerChips } from "@/lib/format";
import type { DetailsState } from "@/hooks/useSwipe";
import { usePartyStore } from "@/store/party";
import { useUi } from "@/store/ui";

const MARK: Record<string, { text: string; label: string }> = {
  like: { text: "✓", label: "liked" },
  superlike: { text: "✓", label: "super liked" },
  pass: { text: "✗", label: "passed" },
  seen: { text: "✗", label: "seen it" },
};

function MemberRows({ pick }: { pick: GroupPick }) {
  return (
    <ul className="prows" aria-label="How everyone swiped">
      {pick.members.map((m) => {
        const mark = m.action ? MARK[m.action] : undefined;
        return (
          <li key={m.id} data-testid="party-member-row">
            <b>{m.name}</b>
            <span className={`pmark ${m.action ?? "none"}`} aria-label={mark?.label ?? "no swipe"}>
              {mark?.text ?? "–"}
            </span>
            <em>{m.percent}%</em>
          </li>
        );
      })}
    </ul>
  );
}

export default function PartyMatch() {
  const code = normCode(useParams().code);
  const navigate = useNavigate();
  const token = usePartyStore((s) => s.parties[code]?.token);
  const leave = usePartyStore((s) => s.leave);
  const markShown = usePartyStore((s) => s.markShown);
  const [party, setParty] = useState<PartyState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);
  const [ended, setEnded] = useState<{ host: boolean; expired?: boolean } | null>(null);
  const [busy, setBusy] = useState(false);
  const showToast = useUi((s) => s.showToast);
  const back = `/party/${encodeURIComponent(code)}`;

  useEffect(() => {
    if (!token) return;
    let stop = false;
    partyApi.get(code, token).then(
      (p) => {
        if (stop) return;
        if (p.status === "closed") {
          setEnded({ host: p.members.some((m) => m.is_you && m.is_host) });
          leave(code);
          return;
        }
        setParty(p);
        if (p.match) markShown(code, matchKey(p.match));
      },
      (e: unknown) => {
        if (stop) return;
        if (isClosed(e) || isGone(e)) {
          setEnded({ host: false, expired: isGone(e) });
          leave(code);
        } else if (e instanceof ApiError && e.status === 401) leave(code);
        else setError(e instanceof Error ? e.message : "Something went wrong");
      },
    );
    return () => {
      stop = true;
    };
  }, [code, token, attempt, leave, markShown]);

  // keep following the party: the host may start a vote or end the party while this screen is open
  const loaded = party !== null;
  useEffect(() => {
    if (!token || !loaded) return;
    let stop = false;
    let timer: number | undefined;
    const tick = async () => {
      if (document.visibilityState !== "hidden") {
        try {
          const p = await partyApi.get(code, token);
          if (stop) return;
          if (p.status === "voting") {
            navigate(back);
            return;
          }
          if (p.status === "closed") {
            setEnded({ host: p.members.some((m) => m.is_you && m.is_host) });
            leave(code);
            return;
          }
          if (p.status === "matched") {
            setParty(p);
            if (p.match) markShown(code, matchKey(p.match));
          }
        } catch (e: unknown) {
          if (stop) return;
          if (isClosed(e) || isGone(e)) {
            setEnded({ host: false, expired: isGone(e) });
            leave(code);
            return;
          }
        }
      }
      if (!stop) timer = window.setTimeout(() => void tick(), POLL_MS);
    };
    timer = window.setTimeout(() => void tick(), POLL_MS);
    return () => {
      stop = true;
      window.clearTimeout(timer);
    };
  }, [code, token, loaded, navigate, back, leave, markShown]);

  const pick = party?.match ?? null;
  const host = !!party?.members.some((m) => m.is_you && m.is_host);
  const compromise = pick?.perfect === false && !pick.vote_winner;
  const title = pick?.vote_winner
    ? "The group voted!"
    : compromise
      ? "No perfect match tonight — here's the best compromise"
      : pick && !pick.everyone_liked
        ? "Tonight's group pick"
        : "It's a group match!";
  const startVote = async () => {
    if (!token) return;
    setBusy(true);
    try {
      await partyApi.startVote(code, token);
      navigate(back);
    } catch (e) {
      showToast(hostErrorText(e));
      setBusy(false);
    }
  };

  if (ended) {
    return (
      <Frame tabs={false} header={<LaptopHeader />}>
        <PartyClosed host={ended.host} expired={ended.expired} />
      </Frame>
    );
  }

  let body;
  if (!token) {
    body = (
      <Empty title="You're not in this party">
        <Link to={back} className="ghost2">
          Join {code}
        </Link>
      </Empty>
    );
  } else if (error) {
    body = (
      <ErrorState title="Something went wrong" message={error} onRetry={() => setAttempt((a) => a + 1)} />
    );
  } else if (!party) {
    body = <Skeleton style={{ height: 320, borderRadius: 22 }} />;
  } else if (!pick) {
    body = (
      <Empty title="No group pick yet">
        <span>Keep swiping: the host reveals the pick.</span>
      </Empty>
    );
  } else {
    const m = pick.movie;
    const chips = providerChips(m);
    body = (
      <>
        <div className="pmatch">
          <Link
            to={moviePath(m)}
            state={{ fromParty: code } satisfies DetailsState}
            aria-label={`${m.title} details`}
          >
            {m.poster_url ? <img src={m.poster_url} alt="" /> : null}
          </Link>
          <div>
            <h2>
              <Link to={moviePath(m)} state={{ fromParty: code } satisfies DetailsState} className="plink">
                {m.title}
              </Link>
            </h2>
            {m.year ? <p>{m.year}</p> : null}
            <strong className="pbig" aria-label={`${pick.group_percent}% group match`}>
              {pick.group_percent}%
            </strong>
            <small>group match</small>
            {pick.everyone_liked ? <span className="ptag">Everyone liked this</span> : null}
          </div>
        </div>
        <MemberRows pick={pick} />
        <section className="wtw" aria-label="Where to watch">
          <small>Where to watch</small>
          {chips.length ? (
            <div className="prov">
              {chips.map((c) => (
                <span key={c.label} className={c.kind === "other" ? "" : c.kind}>
                  {c.label}
                </span>
              ))}
            </div>
          ) : (
            <small style={{ color: "var(--text)" }}>
              {m.availability_summary || "Not streaming in the US right now"}
            </small>
          )}
        </section>
        {party.runners_up.length ? (
          <section aria-label="Also liked tonight">
            <h3 style={{ margin: "6px 0", color: "var(--title)", fontSize: 14 }}>Also liked tonight</h3>
            <ul className="prows">
              {party.runners_up.slice(0, 2).map((r) => (
                <li key={r.movie.id}>
                  <b>
                    <Link
                      to={moviePath(r.movie)}
                      state={{ fromParty: code } satisfies DetailsState}
                      className="plink"
                    >
                      {r.movie.title}
                    </Link>
                  </b>
                  {r.movie.year ? <small>{r.movie.year}</small> : null}
                  <em>{r.group_percent}%</em>
                </li>
              ))}
            </ul>
          </section>
        ) : null}
      </>
    );
  }

  return (
    <Frame tabs={false} header={<LaptopHeader />}>
      <div className="page party" style={{ gap: 14 }}>
        <div className="bar phone-only">
          <Wordmark />
        </div>
        <h1 className="h" style={{ fontSize: 27, marginTop: 18 }}>
          {title}
        </h1>
        {body}
        <div
          style={{ display: "flex", flexDirection: "column", gap: 10, marginTop: "auto", paddingBottom: 16 }}
        >
          {token && compromise && host ? (
            <button type="button" className="cta" disabled={busy} onClick={() => void startVote()}>
              Start a quick vote
            </button>
          ) : null}
          {token ? (
            <button
              type="button"
              className={compromise && host ? "ghost2" : "cta"}
              onClick={() => navigate(back)}
            >
              Keep swiping
            </button>
          ) : null}
          {token && host && pick && !compromise && !pick.vote_winner ? (
            <button type="button" className="ghost2" disabled={busy} onClick={() => void startVote()}>
              Not sure? Start a quick vote
            </button>
          ) : null}
          <button
            type="button"
            className="ghost2"
            onClick={() => {
              if (token) void leaveParty(code, token, () => navigate("/mood"));
              else navigate("/mood");
            }}
          >
            Leave party
          </button>
          {token && host ? (
            <EndParty
              code={code}
              token={token}
              onEnded={() => {
                setEnded({ host: true });
                leave(code);
              }}
            />
          ) : null}
        </div>
      </div>
    </Frame>
  );
}
