/**
 * The match screen shows the live match %: the one /api/match recomputed from the whole session at reveal (the same
 * number the movie's details give for that session now, and the one its "why" sentence explains), never the lower %
 * the card was dealt with before the likes. A normal session of 8 likes ends at 60% or more.
 */
import { expect, test, type Request } from "@playwright/test";
import { key, prepare, resetServer, revealMatch, startGuest, topCard, watch } from "./helpers";

test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

interface MatchBody {
  movie: { id: number; match_percent: number };
  match_percent: number;
  why: { text: string };
}

test("the match % shown is the live % at reveal, and 8 likes reach at least 60%", async ({
  page,
  context,
}) => {
  await prepare(context);
  const { errors } = watch(page);
  let matchRequest: Request | null = null;
  const matchResponse = page.waitForResponse((res) => {
    if (!res.url().endsWith("/api/match") || res.request().method() !== "POST") return false;
    matchRequest = res.request();
    return true;
  });

  await startGuest(page, ["Cozy"]);
  for (let likes = 0; likes < 8; likes++) {
    if (page.url().endsWith("/match")) break; // the meter got ready and revealed the match on its own
    await expect(topCard(page)).toBeVisible();
    await key(page, "ArrowRight");
  }
  if (!page.url().endsWith("/match")) await revealMatch(page);
  await expect(page).toHaveURL(/\/match$/);

  const res = await matchResponse;
  expect(res.ok()).toBe(true);
  const body = (await res.json()) as MatchBody;
  expect(body.match_percent).toBe(body.movie.match_percent);

  // what the screen shows is the response's live %
  const pct = page.getByTestId("match-reveal").getByRole("img", { name: /^\d+% match$/ });
  await expect(pct).toHaveAccessibleName(`${body.match_percent}% match`);
  await expect(pct).toHaveText(`${body.match_percent}%`, { timeout: 15_000 });
  await expect(page.locator(".why6")).toHaveText(body.why.text);

  // and it is live: the details of the movie for the same session give the same number right now
  const session = (matchRequest as Request | null)?.postDataJSON() as Record<string, unknown>;
  const details = await page.request.post(`/api/movies/${body.movie.id}`, { data: session });
  expect(details.ok()).toBe(true);
  const now = (await details.json()) as { match_percent: number; ratings: { match_percent: number } };
  expect(now.match_percent).toBe(body.match_percent);
  expect(now.ratings.match_percent).toBe(body.match_percent);

  // a normal session: the live match is at least 60%
  expect(body.match_percent).toBeGreaterThanOrEqual(60);
  expect(errors).toEqual([]);
});
