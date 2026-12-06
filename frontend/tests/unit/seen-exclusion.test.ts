import { beforeEach, describe, expect, it } from "vitest";
import {
  carryOver,
  EARLIER_MAX,
  freshSession,
  SESSION_IDLE_MS,
  sessionState,
  useSession,
} from "@/store/session";
import { card } from "./fixtures";

const s = () => useSession.getState();

describe("seen it never comes back (earlier evenings travel as `exclude`)", () => {
  beforeEach(() => useSession.setState({ ...freshSession(), moods: ["cozy"] }));

  it("a mood change carries tonight's swipes and seen answers forward", () => {
    s().swipe(card(1), "like", 0);
    s().swipe(card(2), "pass", 1);
    s().swipe(card(3), "seen", 2);
    s().setMoods(["hyped"]);
    expect(s().swipes).toEqual([]);
    expect(s().seen).toEqual([]);
    expect(s().earlier).toEqual([1, 2, 3]);
    expect(sessionState(s(), []).exclude).toEqual([1, 2, 3]);
  });

  it("starting tonight over keeps only the seen-it marks", () => {
    s().swipe(card(1), "like", 0);
    s().swipe(card(3), "seen", 1);
    s().clearTonight();
    expect(s().earlier).toEqual([3]);
  });

  it("an idle evening expires into earlier ids, the match included", () => {
    s().swipe(card(4), "like", 0);
    useSession.setState({
      match: { result: { movie: { id: 9 } } as never, moods: ["cozy"], at: 0 },
      lastActive: 0,
    });
    s().expireIfIdle(SESSION_IDLE_MS + 1);
    expect(s().earlier).toEqual([4, 9]);
  });

  it("no earlier ids means no exclude field, and the list is capped (newest kept)", () => {
    expect(sessionState(s(), []).exclude).toBeUndefined();
    const many = Array.from({ length: EARLIER_MAX + 5 }, (_, i) => i + 1);
    const out = carryOver({ earlier: many, swipes: [], seen: [{ id: 7, rating: null }], match: null });
    expect(out).toHaveLength(EARLIER_MAX);
    expect(out.at(-1)).toBe(7);
    expect(out).not.toContain(1);
  });
});
