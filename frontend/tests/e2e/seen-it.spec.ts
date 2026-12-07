/**
 * Seen it never comes back: a movie marked "seen it" tonight is still excluded after the mood changes (a new
 * evening), because the browser carries it forward as `exclude` and the API never suggests excluded ids.
 */
import { expect, test } from "@playwright/test";
import { drag, prepare, resetServer, startGuest, topCard, topTitle } from "./helpers";

test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

test("a movie marked seen it never returns after the mood changes", async ({ page, context }) => {
  await prepare(context);
  await startGuest(page, ["Cozy"]);
  const seenTitle = await topTitle(page);
  const seenId = Number(await topCard(page).getAttribute("data-movie-id"));
  await drag(page, "down");
  const sheet = page.getByRole("dialog", { name: `Seen it: ${seenTitle}` });
  await sheet.getByRole("button", { name: "Loved it" }).click();
  await expect(sheet).toBeHidden();

  // a different mood starts a new evening; the next deck request carries the seen movie as `exclude`
  await page.goto("/mood");
  await page.getByRole("button", { name: "Cozy", exact: true }).click();
  await page.getByRole("button", { name: "Hyped", exact: true }).click();
  const deck = page.waitForResponse((r) => r.url().endsWith("/api/recommendations") && r.ok());
  await page.getByRole("button", { name: "Start swiping" }).click();
  const res = await deck;
  const body = res.request().postDataJSON() as { exclude?: number[]; seen: unknown[] };
  expect(body.exclude).toContain(seenId);
  expect(body.seen).toEqual([]);
  const cards = ((await res.json()) as { cards: { id: number }[] }).cards.map((c) => c.id);
  expect(cards).not.toContain(seenId);
  await expect(topCard(page)).toBeVisible();
  expect(await topTitle(page)).not.toBe(seenTitle);
});
