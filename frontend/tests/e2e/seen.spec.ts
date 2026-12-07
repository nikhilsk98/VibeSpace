/**
 * Regression for the seen-it bug: a movie answered "Seen it" must never come back, on the deck, as the match, among
 * its runners-up, or in Tonight, even when the API sends it again (an older API did). Every suggestion request
 * carries the seen answers (with rating), the passes, the likes and the super likes, plus the guest session id.
 */
import { expect, test, type Request } from "@playwright/test";
import { key, prepare, resetServer, revealMatch, startGuest, tab, topCard, topTitle } from "./helpers";

test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

test("a movie marked seen never comes back on the deck, as the match or in Tonight", async ({
  page,
  context,
}) => {
  await prepare(context);
  let seenCard: Record<string, unknown> | null = null;
  const bodies: Record<string, unknown>[] = [];
  const sessionIds = new Set<string>();
  const remember = (req: Request) => {
    bodies.push(req.postDataJSON() as Record<string, unknown>);
    const sid = req.headers()["x-session-id"];
    if (sid) sessionIds.add(sid);
  };
  // play an API that keeps suggesting the seen movie: first in every deck batch and among the runners-up
  await page.route("**/api/recommendations", async (route) => {
    remember(route.request());
    const res = await route.fetch();
    const json = (await res.json()) as { cards: Record<string, unknown>[] };
    if (seenCard) json.cards = [seenCard, ...json.cards.filter((c) => c.id !== seenCard?.id)];
    await route.fulfill({ response: res, json });
  });
  await page.route("**/api/match", async (route) => {
    remember(route.request());
    const res = await route.fetch();
    const json = (await res.json()) as { runners_up: Record<string, unknown>[] };
    if (seenCard) json.runners_up = [seenCard, ...json.runners_up];
    await route.fulfill({ response: res, json });
  });

  await startGuest(page, ["Cozy", "Laughing"]);
  const seenId = Number(await topCard(page).getAttribute("data-movie-id"));
  const seenTitle = await topTitle(page);
  await key(page, "ArrowDown");
  const sheet = page.getByRole("dialog", { name: `Seen it: ${seenTitle}` });
  await sheet.getByRole("button", { name: "Loved it" }).click();
  await expect(sheet).toBeHidden();
  seenCard = await page.evaluate(
    (id) =>
      (
        JSON.parse(localStorage.getItem("vibespace-session") ?? "{}") as {
          state?: { swipes?: { id: number; card: Record<string, unknown> }[] };
        }
      ).state?.swipes?.find((s) => s.id === id)?.card ?? null,
    seenId,
  );
  expect(seenCard?.id).toBe(seenId);

  // like, pass, super like and like again: the seen movie never reaches the top of the deck
  for (const k of ["ArrowRight", "ArrowLeft", "ArrowUp", "ArrowRight"] as const) {
    await expect(topCard(page)).toBeVisible();
    expect(await topTitle(page)).not.toBe(seenTitle);
    await key(page, k);
  }
  await expect.poll(() => bodies.length).toBeGreaterThan(1);
  const last = bodies.at(-1) ?? {};
  expect(last.seen).toEqual(expect.arrayContaining([{ id: seenId, rating: "loved" }]));
  expect((last.liked as number[]).length).toBeGreaterThan(0);
  expect((last.superliked as number[]).length).toBe(1);
  expect((last.passed as number[]).length).toBe(1);
  expect(sessionIds.size).toBe(1);

  await revealMatch(page);
  await expect(page.getByRole("heading", { name: "It's a movie match" })).toBeVisible();
  // the heading shows while /api/match is still on its way: wait for the match itself before leaving the page
  // (against a deployed API the answer takes long enough for the navigation below to drop it)
  await expect(page.getByTestId("match-reveal")).toBeVisible({ timeout: 30_000 });
  await expect(page.getByText(seenTitle, { exact: true })).toHaveCount(0);
  const matchBody = bodies.at(-1) ?? {};
  expect(matchBody.seen).toEqual(expect.arrayContaining([{ id: seenId, rating: "loved" }]));

  await page.goto("/matches");
  await expect(tab(page, "Matches")).toBeVisible();
  await expect(page.getByText("TONIGHT'S MATCH")).toBeVisible();
  await expect(page.getByText(seenTitle, { exact: true })).toHaveCount(0);
});
