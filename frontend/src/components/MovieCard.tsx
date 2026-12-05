/** The swipe card: trailer / poster, "Tap for details", match ring, the four stamps and the information block. */
import type { ReactNode } from "react";
import type { Card } from "@/api/types";
import { MatchRing } from "@/components/Ring";
import { genreLabel, initials, providerChips, runtimeText } from "@/lib/format";
import { castLine } from "@/lib/swipe";

export function MovieCardBody({
  card,
  media,
  onOpen,
}: {
  card: Card;
  media?: ReactNode;
  onOpen?: () => void;
}) {
  const image = card.poster_url ?? card.backdrop_url;
  const chips = providerChips(card);
  return (
    <>
      <div className="media">
        {image ? <img src={image} alt="" draggable={false} decoding="async" /> : null}
        {media}
        <div className="shade" />
      </div>
      <div className="ctop">
        {onOpen ? (
          <button
            type="button"
            className="hint"
            aria-label={`Details for ${card.title}`}
            // pointer taps are handled by the deck (a tap anywhere on the card); this is for keyboards
            onClick={(e) => {
              if (e.detail === 0) onOpen();
            }}
          >
            Tap for details
          </button>
        ) : (
          <span className="hint">Tap for details</span>
        )}
        <MatchRing percent={card.match_percent} />
      </div>
      <div className="stamp r" aria-hidden="true">
        LIKE
      </div>
      <div className="stamp l" aria-hidden="true">
        NOPE
      </div>
      <div className="stamp u" aria-hidden="true">
        SUPER LIKE
      </div>
      <div className="stamp d" aria-hidden="true">
        SEEN IT
      </div>
      <div className="inf">
        <h2>{card.title}</h2>
        <div className="meta2">
          {card.year ? <span>{card.year}</span> : null}
          {runtimeText(card.runtime) ? <span>{runtimeText(card.runtime)}</span> : null}
          {card.genres.length ? <span>{card.genres.slice(0, 2).map(genreLabel).join(", ")}</span> : null}
        </div>
        {card.intro ? <p className="intro">{card.intro}</p> : null}
        {card.vibe_tags.length ? (
          <div className="vt">
            {card.vibe_tags.slice(0, 3).map((t) => (
              <span key={t}>{t}</span>
            ))}
          </div>
        ) : null}
        {card.cast.length ? (
          <div className="cast">
            {card.cast.slice(0, 4).map((c) => (
              <i key={c.name} aria-hidden="true">
                {c.photo_url ? (
                  <img src={c.photo_url} alt="" draggable={false} loading="lazy" />
                ) : (
                  initials(c.name)
                )}
              </i>
            ))}
            <small>{castLine(card)}</small>
          </div>
        ) : null}
        <div className="wtw">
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
            <small style={{ color: "var(--text)" }}>Not streaming in the US right now</small>
          )}
        </div>
      </div>
    </>
  );
}
