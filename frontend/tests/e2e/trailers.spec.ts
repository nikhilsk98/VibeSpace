/**
 * Trailer checks: on 30 cards in a row the top card's trailer plays muted (or keeps the poster cleanly), only the top
 * card has a player, and a swipe unloads it; the details preview stops at 30 s; nothing plays with sound until the
 * setting is on and the person has interacted with the page.
 */
import { expect, test } from "@playwright/test";
import { key, prepare, resetServer, startGuest, topCard, topTitle } from "./helpers";

test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

test("30 cards: one muted player behind the top card, unloaded on every swipe", async ({ page, context }) => {
  test.setTimeout(180_000);
  await prepare(context);
  await startGuest(page, ["Hyped"]);
  const seen = new Set<string>();
  let played = 0;
  let poster = 0;
  for (let i = 0; i < 30; i++) {
    // the meter got ready and the match revealed itself after the last swipe (a deployed API gets there in about 9
    // likes): close it and keep swiping
    await page.waitForTimeout(300);
    if (/\/match$/.test(page.url())) {
      await page.getByRole("button", { name: "Close" }).filter({ visible: true }).first().click();
      await expect(page).toHaveURL(/\/swipe$/);
      await expect(topCard(page)).toBeVisible();
    }
    const title = await topTitle(page);
    expect(seen.has(title), `the deck repeated ${title}`).toBe(false);
    seen.add(title);
    const trailer = topCard(page).getByTestId("card-trailer");
    if ((await trailer.count()) === 0) {
      // no trailer for this movie: the poster is the card
      await expect(topCard(page).locator("img").first()).toBeVisible();
      poster++;
    } else {
      await expect(trailer).toHaveAttribute("data-state", /playing|failed/, { timeout: 10_000 });
      if ((await trailer.getAttribute("data-state")) === "playing") {
        played++;
        const src = (await trailer.locator("iframe").getAttribute("src")) ?? "";
        expect(src).toContain("mute=1");
        await expect(
          topCard(page).getByRole("button", { name: /^Trailer playing.*\. Pause the .+ trailer$/ }),
        ).toContainText("Trailer playing, muted");
      } else {
        await expect(topCard(page).locator("img").first()).toBeVisible();
        poster++;
      }
    }
    // only the top card ever has a player, and a swipe unloads it
    const frames = page.locator('iframe[src*="youtube-nocookie.com/embed/"]');
    expect(await frames.count()).toBeLessThanOrEqual(1);
    const src = (await frames.count()) ? await frames.first().getAttribute("src") : null;
    await key(page, i % 3 === 0 ? "ArrowLeft" : "ArrowRight").catch(async () => {
      // the meter reached 75%: the match shows itself; keep swiping
      await expect(page).toHaveURL(/\/match$/);
      await page.getByRole("button", { name: "Keep swiping" }).click();
      await expect(page).toHaveURL(/\/swipe$/);
    });
    if (src) await expect(page.locator(`iframe[src="${src}"]`)).toHaveCount(0);
  }
  expect(played + poster).toBe(30);
  expect(played).toBeGreaterThan(0);
  test
    .info()
    .annotations.push({ type: "trailers", description: `${played} played, ${poster} kept the poster` });
});

test("the details preview plays 30 seconds, then stops with a replay", async ({ page, context }) => {
  await prepare(context, { speed: 12 });
  await startGuest(page);
  await page.keyboard.press("Enter");
  await expect(page).toHaveURL(/\/movie\//);
  await expect(page.getByText(/^0:\d\d \/ 0:30$/)).toBeVisible();
  await expect(page.getByText("0:30 / 0:30")).toBeVisible({ timeout: 15_000 });
  await page.waitForTimeout(1500);
  await expect(page.getByText("0:30 / 0:30")).toBeVisible();
  await expect(page.getByRole("button", { name: "Replay the preview" })).toBeVisible();
  await expect(page.getByTestId("preview")).toHaveAttribute("data-state", "paused");
});

test("no sound without the setting and a gesture", async ({ page, context }) => {
  await prepare(context);
  await context.addInitScript(() => {
    // a fresh page load: no gesture yet (Playwright's own navigation would count as one)
    Object.defineProperty(navigator, "userActivation", {
      configurable: true,
      get: () => ({ hasBeenActive: (window as { __tapped?: boolean }).__tapped === true, isActive: false }),
    });
    window.addEventListener("pointerdown", () => ((window as { __tapped?: boolean }).__tapped = true), true);
    localStorage.setItem(
      "vibespace-settings",
      JSON.stringify({ state: { tutorialSeen: true, sound: true, autoplay: true }, version: 1 }),
    );
    localStorage.setItem(
      "vibespace-session",
      JSON.stringify({
        state: { moods: ["cozy"], swipes: [], seen: [], lastActive: Date.now() },
        version: 1,
      }),
    );
  });
  // straight to the deck: no gesture yet, so the trailer starts muted even with sound on
  await page.goto("/swipe");
  const trailer = topCard(page).getByTestId("card-trailer");
  await expect(trailer).toHaveAttribute("data-state", "playing");
  expect(await trailer.locator("iframe").getAttribute("src")).toContain("mute=1");
  await expect(
    topCard(page).getByRole("button", { name: /^Trailer playing.*\. Pause the .+ trailer$/ }),
  ).toContainText("Trailer playing, muted");
  // the details preview is opened by a tap (a gesture): with the setting on, it plays with sound
  await topCard(page).locator("h2").click();
  await expect(page).toHaveURL(/\/movie\//);
  await expect(page.getByTestId("preview")).toHaveAttribute("data-state", "playing");
  await expect(page.getByRole("button", { name: "Turn sound off" })).toHaveAttribute("aria-pressed", "true");
});
