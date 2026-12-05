import { useCallback, useEffect, useState } from "react";
import { useParams } from "react-router-dom";
import type { Member, MemberMatch, SwipeAction } from "@/api/types";
import { EmptyState, ErrorState, Loading } from "@/components/States";
import { SwipeDeck } from "@/components/SwipeDeck";
import { useRoom, useRoomResults, useRoomSwipe } from "@/hooks/api";
import { percent } from "@/lib/dna";
import { EMPTY_DECK, useDeckStore } from "@/store/deck";

/** "You" for the caller, else the member's display name. */
function nameOf(m: Member | MemberMatch): string {
  return m.is_you ? "You" : (m.display_name ?? `Guest ${m.member}`);
}

export default function RoomPage() {
  const { code = "" } = useParams();
  const deckId = `room:${code}`;
  const room = useRoom(code);
  const results = useRoomResults(code, room.isSuccess);
  const swipe = useRoomSwipe(code);
  const deck = useDeckStore((s) => s.decks[deckId] ?? EMPTY_DECK);
  const { setCards, swipeTop, receiveNext, undo } = useDeckStore();
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (room.data) setCards(deckId, room.data.cards);
  }, [room.data, deckId, setCards]);

  const onSwipe = useCallback(
    (action: SwipeAction) => {
      const card = swipeTop(deckId, action);
      if (!card) return;
      swipe.mutate(
        { movieId: card.movie_id, action },
        { onSuccess: (res) => receiveNext(deckId, res.cards), onError: () => undo(deckId, card) },
      );
    },
    [deckId, swipe, swipeTop, receiveNext, undo],
  );

  if (room.isPending) return <Loading label="Loading room" />;
  if (room.isError) return <ErrorState error={room.error} onRetry={() => void room.refetch()} />;

  const shareUrl = `${window.location.origin}/join/${room.data.code}`;
  async function copyLink() {
    try {
      await navigator.clipboard.writeText(shareUrl);
      setCopied(true);
    } catch {
      setCopied(false);
    }
  }

  const members = results.data?.members ?? room.data.members;
  return (
    <div className="space-y-6">
      <header className="space-y-2">
        <h1 className="text-2xl font-bold">Room {room.data.code}</h1>
        <p className="text-sm text-slate-600 dark:text-slate-300">
          Share the code <strong data-testid="room-code">{room.data.code}</strong> or the link.{" "}
          <button
            type="button"
            className="font-semibold text-violet-700 underline dark:text-violet-300"
            onClick={() => void copyLink()}
          >
            {copied ? "Link copied" : "Copy link"}
          </button>
        </p>
        <p className="text-sm" aria-live="polite" data-testid="room-members">
          {members.length} {members.length === 1 ? "member" : "members"}: {members.map(nameOf).join(", ")}
        </p>
      </header>
      <div className="grid gap-8 md:grid-cols-2">
        <div>
          {swipe.isError && <ErrorState error={swipe.error} />}
          <SwipeDeck cards={deck.queue} onSwipe={onSwipe} busy={swipe.isPending} />
        </div>
        <section aria-labelledby="results" className="space-y-3">
          <h2 id="results" className="text-lg font-semibold">
            Live results
          </h2>
          {results.isError && <ErrorState error={results.error} />}
          {results.data && results.data.results.length === 0 && (
            <EmptyState title="No results yet">Results appear after the first likes.</EmptyState>
          )}
          {results.data && results.data.results.length > 0 && (
            <ol className="space-y-3" data-testid="room-results">
              {results.data.results.slice(0, 5).map((r, i) => (
                <li
                  key={r.movie_id}
                  className="rounded-2xl border border-slate-200 p-3 dark:border-slate-800"
                >
                  <p className="font-semibold">
                    {i + 1}. {r.title}{" "}
                    <span className="text-sm font-normal text-slate-500 dark:text-slate-400">
                      fairness {percent(r.fairness_score)}
                    </span>
                    {r.everyone_liked && <span className="sr-only"> (everyone liked it)</span>}
                  </p>
                  <ul className="mt-2 space-y-1">
                    {r.members.map((m) => (
                      <li key={m.member} className="flex items-center gap-2 text-sm">
                        <span className="w-20 truncate">{nameOf(m)}</span>
                        <span
                          className="h-2 flex-1 overflow-hidden rounded bg-slate-200 dark:bg-slate-800"
                          aria-hidden="true"
                        >
                          <span className="block h-full bg-violet-600" style={{ width: percent(m.match) }} />
                        </span>
                        <span className="w-10 text-right">{percent(m.match)}</span>
                      </li>
                    ))}
                  </ul>
                </li>
              ))}
            </ol>
          )}
        </section>
      </div>
    </div>
  );
}
