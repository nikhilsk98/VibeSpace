/**
 * Guest flow on phone and laptop: landing → mood → deck with a muted trailer (and the poster when YouTube is
 * blocked), the four swipe directions by drag and by keyboard, undo, then meter → match → details → seen it →
 * Matches → Profile.
 */
import { expect, test } from "@playwright/test";
import {
  drag,
  key,
  prepare,
  resetServer,
  revealMatch,
  startGuest,
  tab,
  topCard,
  topTitle,
  visible,
  watch,
} from "./helpers";

test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

test("the top card plays its trailer muted, inline and without YouTube cookies", async ({
  page,
  context,
}) => {
  await prepare(context);
  const { errors } = watch(page);
  await startGuest(page);
  const trailer = page.getByTestId("card-trailer").first();
  await expect(trailer.locator('iframe[src*="youtube-nocookie.com/embed/"]')).toHaveCount(1);
  await expect(trailer).toHaveAttribute("data-state", "playing");
  const src = (await trailer.locator("iframe").getAttribute("src")) ?? "";
  expect(src).toContain("mute=1");
  expect(src).toContain("playsinline=1");
  expect(src).toContain("enablejsapi=1");
  await expect(
    visible(page.getByRole("button", { name: /^Trailer playing.*\. Pause the .+ trailer$/ })),
  ).toContainText("Trailer playing, muted");
  expect((await context.cookies()).filter((c) => /youtube|google/.test(c.domain))).toEqual([]);
  expect(errors).toEqual([]);
});

test("the poster stays when YouTube is blocked", async ({ page, context }) => {
  await prepare(context, { yt: "block" });
  await startGuest(page);
  const trailer = page.getByTestId("card-trailer").first();
  await expect(trailer).toHaveAttribute("data-state", "failed", { timeout: 15_000 });
  await expect(topCard(page).locator("img").first()).toBeVisible();
  await expect(page.getByRole("button", { name: /(Pause the .+ trailer$|^Play trailer for )/ })).toHaveCount(
    0,
  );
});

test("all four swipe directions by drag, the keyboard, and undo", async ({ page, context }) => {
  await prepare(context);
  const { errors } = watch(page);
  // the meter is the API's (fit, consistency and lead): remember what the latest deck response said
  const meters: number[] = [];
  page.on("response", async (res) => {
    if (!res.url().endsWith("/api/recommendations") || !res.ok()) return;
    const body = (await res.json().catch(() => null)) as { meter?: { percent?: number } } | null;
    if (typeof body?.meter?.percent === "number") meters.push(body.meter.percent);
  });
  await startGuest(page);

  const shortlist = () =>
    visible(page.getByRole("link", { name: /^Shortlist, (no movies|1 movie|\d+ movies)$/ }));
  const first = await topTitle(page);
  await drag(page, "right");
  await expect.poll(() => topTitle(page)).not.toBe(first);
  const laptop = (page.viewportSize()?.width ?? 0) >= 900;
  if (!laptop) await expect(shortlist()).toHaveAccessibleName("Shortlist, 1 movie");
  else await expect(page.getByRole("region", { name: "You liked tonight" })).toContainText(first);

  const second = await topTitle(page);
  await drag(page, "left");
  await expect.poll(() => topTitle(page)).not.toBe(second);

  const third = await topTitle(page);
  await drag(page, "up");
  await expect.poll(() => topTitle(page)).not.toBe(third);
  // after a like and a super like the meter has moved, and it shows what the API last said
  await expect.poll(() => meters.at(-1) ?? 0).toBeGreaterThan(0);
  await expect
    .poll(async () => {
      const pct = `${meters.at(-1)}%`;
      return visible(
        page
          .getByRole("button", { name: `Match ${pct}, open the match meter` })
          .or(page.getByRole("region", { name: "Match meter" }).getByText(pct, { exact: true })),
      ).isVisible();
    })
    .toBe(true);

  const fourth = await topTitle(page);
  await drag(page, "down");
  const seen = page.getByRole("dialog", { name: `Seen it: ${fourth}` });
  await expect(seen).toBeVisible();
  await seen.getByRole("button", { name: "Loved it" }).click();
  await expect(seen).toBeHidden();
  await expect.poll(() => topTitle(page)).not.toBe(fourth);

  // keyboard: right, left, up, down (Escape on the seen sheet rates later)
  await key(page, "ArrowRight");
  await key(page, "ArrowLeft");
  await key(page, "ArrowUp");
  const kd = await topTitle(page);
  await key(page, "ArrowDown");
  await expect(page.getByRole("dialog", { name: `Seen it: ${kd}` })).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);

  // undo brings the last card back
  const now = await topTitle(page);
  await visible(page.getByRole("button", { name: "Undo" })).click();
  await expect.poll(() => topTitle(page)).not.toBe(now);
  expect(await topTitle(page)).toBe(kd);
  expect(errors).toEqual([]);
});

test("meter → match → details → seen it → Matches → Profile", async ({ page, context }) => {
  await prepare(context);
  const { errors } = watch(page);
  await startGuest(page, ["Cozy", "Laughing"]);
  const liked: string[] = [];
  for (let i = 0; i < 3; i++) {
    liked.push(await topTitle(page));
    await key(page, "ArrowRight");
  }
  await revealMatch(page);
  await expect(page.getByRole("heading", { name: "It's a movie match" })).toBeVisible();
  const movie = page.getByRole("link", { name: / details$/ });
  await expect(movie).toBeVisible();
  const title = ((await movie.locator("b").textContent()) ?? "").trim();
  await movie.click();
  await expect(page).toHaveURL(/\/movie\/\d+-/);
  await expect(page.getByRole("heading", { name: title, level: 1 })).toBeVisible();
  await expect(page.getByText("Why we picked this")).toBeVisible();

  await visible(page.getByRole("button", { name: "Seen it" })).click();
  const sheet = page.getByRole("dialog", { name: `Seen it: ${title}` });
  await sheet.getByRole("button", { name: "Not for me" }).click();
  await expect(sheet).toBeHidden();

  // details closes back to the match, the match closes back to the deck (tabs are hidden on both phone pages)
  await visible(page.getByRole("button", { name: "Close" })).click();
  await expect(page).toHaveURL(/\/match$/);
  await visible(page.getByRole("button", { name: "Close" })).click();
  await expect(page).toHaveURL(/\/swipe$/);
  await tab(page, "Matches").click();
  await expect(page).toHaveURL(/\/matches$/);
  await expect(page.getByText("You're in guest mode. Sign in to keep these after you leave.")).toBeVisible();
  for (const t of liked) await expect(page.getByText(t, { exact: true }).first()).toBeVisible();

  await tab(page, "Profile").click();
  await expect(page.getByRole("heading", { name: "Profile", level: 1 })).toBeVisible();
  await expect(page.getByText("Guest", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Light" }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
  expect(errors).toEqual([]);
});

test("a dragged card stays on top: its stamp is visible and it covers the buttons", async ({
  page,
  context,
}) => {
  await prepare(context);
  await startGuest(page);
  const card = topCard(page);
  const box = await card.boundingBox();
  if (!box) throw new Error("no top card");
  const [x, y] = [box.x + box.width / 2, box.y + box.height / 2];
  // the element painted at a point belongs to the card (not the top bar, a column edge or a button)
  const onCard = (px: number, py: number) =>
    page.evaluate((pt) => !!document.elementFromPoint(pt.px, pt.py)?.closest('[data-testid="top-card"]'), {
      px,
      py,
    });
  for (const [dir, dx, dy] of [
    ["u", 0, -150],
    ["d", 0, 150],
    ["l", -150, 0],
    ["r", 150, 0],
  ] as const) {
    await page.mouse.move(x, y);
    await page.mouse.down();
    // held past the swipe distance (100 px), as people do before letting go
    for (let i = 1; i <= 5; i++) await page.mouse.move(x + (dx * i) / 5, y + (dy * i) / 5);
    const stamp = card.locator(`.stamp.${dir}`);
    await expect(stamp).toHaveCSS("opacity", "1");
    const s = await stamp.boundingBox();
    if (!s) throw new Error(`no ${dir} stamp`);
    expect(await onCard(s.x + s.width / 2, s.y + s.height / 2), `${dir} stamp hidden`).toBe(true);
    if (dir === "d") {
      // dragged down over the buttons: the card is drawn over Undo, not under it
      const undo = await page.getByRole("button", { name: /^Undo/ }).boundingBox();
      const c = await card.boundingBox();
      if (undo && c && undo.y > c.y && undo.y + undo.height < c.y + c.height)
        expect(await onCard(undo.x + undo.width / 2, undo.y + undo.height / 2), "Undo over the card").toBe(
          true,
        );
    }
    // let go at 30 px: past a tap, short of a swipe, so the card springs back
    for (let i = 4; i >= 1; i--) await page.mouse.move(x + (dx * i) / 5, y + (dy * i) / 5);
    await page.mouse.up();
    await expect(page).toHaveURL(/\/swipe$/);
    await expect(stamp).toHaveCSS("opacity", "0");
  }
});

test("Matches lists run in two columns on a laptop, one on a phone", async ({ page, context }) => {
  await prepare(context);
  await startGuest(page);
  const liked = [await topTitle(page)];
  await key(page, "ArrowRight");
  await expect.poll(() => topTitle(page)).not.toBe(liked[0]);
  liked.push(await topTitle(page));
  await key(page, "ArrowRight");
  await page.goto("/matches");
  const rows = page.locator("h2.when", { hasText: "You liked tonight" }).locator("+ ul > li");
  await expect(rows).toHaveCount(2);
  const [a, b] = [await rows.nth(0).boundingBox(), await rows.nth(1).boundingBox()];
  if (!a || !b) throw new Error("the liked rows have no layout");
  if ((page.viewportSize()?.width ?? 0) >= 900) {
    // side by side: same row, the second one to the right
    expect(Math.abs(a.y - b.y)).toBeLessThan(2);
    expect(b.x).toBeGreaterThan(a.x + a.width - 1);
  } else {
    expect(b.y).toBeGreaterThanOrEqual(a.y + a.height - 1);
  }
});

test("the tutorial shows once for first-timers", async ({ page, context }) => {
  await prepare(context, { tutorial: true });
  await startGuest(page);
  const tut = page.getByRole("dialog", { name: /tutorial|How to swipe/i });
  await expect(tut).toBeVisible();
  await tut.getByRole("button", { name: "Skip" }).click();
  await expect(tut).toBeHidden();
  await page.reload();
  await expect(topCard(page)).toBeVisible();
  await expect(page.getByRole("dialog")).toHaveCount(0);
});

test("unknown pages and old links", async ({ page, context }) => {
  await prepare(context);
  await page.goto("/no/such/page");
  await expect(page.getByRole("heading", { name: "This page isn't here" })).toBeVisible();
  await page.getByRole("link", { name: "Pick a mood" }).click();
  await expect(page).toHaveURL(/\/mood$/);
  await page.goto("/movie/999999999-nothing");
  await expect(page.getByText(/couldn.t find|isn.t here|not found/i).first()).toBeVisible();
});
