/**
 * Bug sweep: every screen and state of the UI checklist, as a guest and signed in, on phone and laptop. Each state
 * must have no console errors or unhandled rejections, no failed requests (4xx/5xx) other than the expected ones
 * (401 for guests on account endpoints, the 404 of a movie that does not exist), no broken images, no horizontal
 * overflow or clipped text, and no serious or critical axe violations (WCAG 2.1 A/AA).
 * Runs against the local stack, or any deployment with E2E_BASE_URL (signed-in states need the Auth emulator:
 * E2E_EMULATOR=1).
 */
import AxeBuilder from "@axe-core/playwright";
import { expect, test, type Page, type Response } from "@playwright/test";
import {
  EMULATOR_FLOWS,
  key,
  prepare,
  resetServer,
  revealMatch,
  startGuest,
  tab,
  testSignIn,
  visible,
} from "./helpers";

type Problem = { state: string; kind: string; detail: string };

class Sweep {
  problems: Problem[] = [];
  private errors: string[] = [];
  private responses: { url: string; status: number; method: string }[] = [];
  constructor(
    private readonly page: Page,
    private readonly project: string,
  ) {
    page.on("console", (m) => {
      if (m.type() === "error") this.errors.push(m.text());
    });
    page.on("pageerror", (e) => this.errors.push(`uncaught: ${e.message}`));
    page.on("response", (r: Response) => {
      if (r.status() >= 400)
        this.responses.push({ url: r.url(), status: r.status(), method: r.request().method() });
    });
  }

  /** Check the current state; `allow` lists expected failed requests ("401 /api/me"). */
  timings: Record<string, number> = {};

  async check(state: string, { allow = [] as string[], axe = true } = {}): Promise<void> {
    const page = this.page;
    const started = Date.now();
    await page.waitForLoadState("networkidle", { timeout: 5_000 }).catch(() => undefined);
    await page.waitForTimeout(400);
    const name = `${this.project}: ${state}`;
    for (const e of this.errors.splice(0)) {
      // a failed request is reported on its own below; the console line about it is the same problem
      if (/Failed to load resource: the server responded with a status of (401|404)/.test(e)) continue;
      this.problems.push({ state: name, kind: "console", detail: e.slice(0, 300) });
    }
    for (const r of this.responses.splice(0)) {
      const path = new URL(r.url).pathname;
      const ok = allow.some((a) => {
        const [status, prefix] = a.split(" ");
        return String(r.status) === status && path.startsWith(prefix ?? "");
      });
      if (!ok)
        this.problems.push({ state: name, kind: "network", detail: `${r.status} ${r.method} ${path}` });
    }
    const layout = await page.evaluate(() => {
      const out: string[] = [];
      const vw = document.documentElement.clientWidth;
      if (document.documentElement.scrollWidth > vw + 1)
        out.push(`overflow: page scrolls sideways (${document.documentElement.scrollWidth} > ${vw})`);
      const visible = (el: Element) => {
        const r = el.getBoundingClientRect();
        const s = getComputedStyle(el);
        // screen-reader-only text (1px boxes, clipped) is hidden on purpose
        return (
          r.width > 1 &&
          r.height > 1 &&
          s.visibility !== "hidden" &&
          !el.closest("[aria-hidden=true], .sr-only")
        );
      };
      for (const img of Array.from(document.images)) {
        if (!visible(img) || !img.getAttribute("src")) continue;
        if (img.complete && img.naturalWidth === 0) out.push(`broken image: ${img.getAttribute("src")}`);
      }
      const scroller = (el: Element) => {
        for (let p = el.parentElement; p; p = p.parentElement) {
          const o = getComputedStyle(p).overflowX;
          if (o === "auto" || o === "scroll") return true;
        }
        return false;
      };
      for (const el of Array.from(
        document.querySelectorAll("button, a, h1, h2, h3, label, p, li, span, strong, b, small"),
      )) {
        if (!visible(el) || scroller(el) || el.closest(".mcard.top.flying, .wall, .tut")) continue;
        const r = el.getBoundingClientRect();
        const text = (el.textContent ?? "").trim().slice(0, 40);
        if (!text) continue;
        if (r.right > vw + 1 || r.left < -1)
          out.push(`off screen: "${text}" (${Math.round(r.left)}..${Math.round(r.right)} of ${vw})`);
        const s = getComputedStyle(el);
        const clips = s.overflowX === "hidden" || s.overflowX === "clip";
        if (
          clips &&
          s.textOverflow !== "ellipsis" &&
          !s.webkitLineClamp?.match(/\d/) &&
          el.scrollWidth > el.clientWidth + 1
        )
          out.push(`clipped text: "${text}"`);
      }
      return out;
    });
    for (const d of layout) this.problems.push({ state: name, kind: "layout", detail: d });
    this.timings[state] = Date.now() - started;
    if (axe) {
      const result = await new AxeBuilder({ page })
        .withTags(["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"])
        .exclude("iframe")
        .analyze();
      for (const v of result.violations) {
        if (v.impact === "serious" || v.impact === "critical")
          this.problems.push({
            state: name,
            kind: `axe ${v.impact}`,
            detail: `${v.id}: ${v.help} (${v.nodes
              .map((n) => n.target.join(" "))
              .slice(0, 3)
              .join(", ")})`,
          });
      }
    }
  }
}

const GUEST_401 = ["401 /api/me", "401 /api/saved", "401 /api/history", "401 /api/matches"];

test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

test("sweep: every guest screen and state", async ({ page, context }, info) => {
  test.setTimeout(600_000);
  await prepare(context, { tutorial: true });
  const s = new Sweep(page, info.project.name);

  await page.goto("/");
  await s.check("landing");
  await visible(page.getByRole("button", { name: "Sign in", exact: true })).click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeVisible();
  await s.check("sign-in sheet");
  await page.keyboard.press("Escape");
  await expect(page.getByRole("dialog")).toHaveCount(0);

  await page.getByRole("link", { name: "Find my movie" }).click();
  await s.check("mood check");
  for (const m of ["Cozy", "Laughing", "Hyped"])
    await page.getByRole("button", { name: m, exact: true }).click();
  // a 4th mood is not added (aria-disabled but still tappable): the hint says to remove one first
  await page.getByRole("button", { name: "Inspired", exact: true }).click({ force: true });
  await expect(page.locator("#mood-hint")).toHaveText(
    "You can pick up to 3. Tap one of your moods to remove it first.",
  );
  await s.check("mood check: a 4th mood is refused");
  await page.getByRole("button", { name: /Add how you feel right now/ }).click();
  await page.getByRole("button", { name: /Stressed/ }).click();
  await s.check("mood check: 3 moods + feeling");
  await page.getByRole("button", { name: "Start swiping" }).click();
  await expect(page.getByRole("dialog", { name: "How to swipe" })).toBeVisible();
  await s.check("deck: tutorial");
  await page.getByRole("button", { name: "Skip" }).click();
  await s.check("deck", { allow: GUEST_401 });
  for (let i = 0; i < 3; i++) await key(page, "ArrowRight");
  await key(page, "ArrowUp");
  await visible(page.getByRole("button", { name: /^Match \d+%, open the match meter$/ })).click();
  await s.check("meter sheet", { allow: GUEST_401 });
  await page.getByRole("dialog").getByRole("button", { name: "Keep swiping" }).click();

  await page.locator(".mcard.top h2").click();
  await expect(page).toHaveURL(/\/movie\//);
  await s.check("details", { allow: GUEST_401 });
  await page.mouse.wheel(0, 1600);
  await page.waitForTimeout(500);
  await s.check("details: scrolled (sticky header)", { allow: GUEST_401 });
  await visible(page.getByRole("button", { name: "+ Save" })).click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeVisible();
  await s.check("details: + Save asks a guest to sign in", { allow: GUEST_401 });
  await page.getByRole("button", { name: "Not now, keep guest mode" }).click();
  await visible(page.getByRole("button", { name: "Seen it" })).click();
  await s.check("seen-it sheet", { allow: GUEST_401 });
  await page.getByRole("dialog").getByRole("button", { name: "Rate later" }).click();
  // opened from the deck's top card, Seen it swipes the card down and goes back to the deck
  await expect(page).toHaveURL(/\/swipe$/);

  await revealMatch(page);
  await page.waitForTimeout(1500); // the reveal animation and the count-up
  await s.check("match", { allow: GUEST_401 });
  // "Will you watch it tonight?": the other top picks (the reveal is no longer replayed)
  await visible(page.getByRole("button", { name: "Show me other picks" })).click();
  await expect(page.getByRole("heading", { name: "Tonight's other top picks" })).toBeVisible();
  await s.check("match: other top picks", { allow: GUEST_401 });

  await page.goto("/matches");
  await s.check("matches: tonight", { allow: GUEST_401 });
  await expect(page.getByRole("heading", { name: "Runners-up" })).toBeVisible();
  await page.getByRole("tab", { name: "Saved" }).click();
  await s.check("matches: saved (guest)", { allow: GUEST_401 });

  await tab(page, "Profile").click();
  await s.check("profile (guest)", { allow: GUEST_401 });
  await page.getByRole("button", { name: "How VibeSpace works" }).click();
  await s.check("how VibeSpace works sheet", { allow: GUEST_401 });
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: "Clear tonight's swipes" }).click();
  await s.check("clear tonight confirm", { allow: GUEST_401 });
  await page.keyboard.press("Escape");
  await page.getByRole("button", { name: /Show all \d+ services/ }).click();
  await s.check("profile: all services", { allow: GUEST_401 });

  await page.getByRole("button", { name: "Light" }).click();
  await page.goto("/swipe");
  await s.check("deck (light)", { allow: GUEST_401 });
  await page.locator(".mcard.top h2").click();
  await s.check("details (light)", { allow: GUEST_401 });
  await page.goto("/matches");
  await s.check("matches (light)", { allow: GUEST_401 });
  await page.goto("/profile");
  await s.check("profile (light)", { allow: GUEST_401 });
  await page.goto("/mood");
  await s.check("mood (light)", { allow: GUEST_401 });
  await page.goto("/");
  await s.check("landing (light)", { allow: GUEST_401 });
  await page.getByRole("button", { name: "Dark" }).count(); // no-op: theme stays light for the rest

  await page.goto("/profile");
  await page.getByRole("button", { name: "How VibeSpace works" }).click();
  await page.getByRole("button", { name: "Show the tutorial again" }).click();
  await expect(page).toHaveURL(/\/swipe$/);
  await expect(page.getByRole("dialog", { name: "How to swipe" })).toBeVisible();
  await s.check("deck: tutorial shown again (light)", { allow: GUEST_401 });
  await page.getByRole("button", { name: "Skip" }).click();

  await page.goto("/nope/nothing");
  await s.check("not found", { allow: GUEST_401 });
  await page.goto("/auth/finish");
  await expect(page.getByRole("heading", { name: "This link doesn't sign you in" })).toBeVisible();
  await s.check("auth finish: not a sign-in link", { allow: GUEST_401 });
  await page.goto("/movie/999999999-nothing");
  await expect(page.getByText("We couldn't find that movie")).toBeVisible();
  await s.check("details: unknown movie", { allow: [...GUEST_401, "404 /api/movies/999999999"] });

  await test.info().attach("sweep-guest.json", {
    body: JSON.stringify(s.problems, null, 2),
    contentType: "application/json",
  });
  expect(s.problems, JSON.stringify(s.problems, null, 2)).toEqual([]);
});

test("sweep: every signed-in screen and state", async ({ page, context }, info) => {
  test.skip(!EMULATOR_FLOWS, "needs the Auth emulator");
  test.setTimeout(180_000);
  await prepare(context);
  const s = new Sweep(page, info.project.name);
  await startGuest(page);
  await key(page, "ArrowUp");
  await key(page, "ArrowRight");
  await testSignIn(page, "Sweep Tester");
  await s.check("deck (signed in)");
  await page.locator(".mcard.top h2").click();
  await expect(page).toHaveURL(/\/movie\//);
  await visible(page.getByRole("button", { name: "+ Save" })).click();
  await expect(visible(page.getByRole("button", { name: /Saved/ }))).toBeVisible();
  await s.check("details: saved");
  await visible(page.getByRole("button", { name: "Close" })).click();
  await page.goto("/matches");
  await s.check("matches: tonight (signed in)");
  await page.getByRole("tab", { name: "Saved" }).click();
  await s.check("matches: saved + past matches");
  await page.goto("/profile");
  await s.check("profile (signed in)");
  await page.getByRole("button", { name: "Reset my taste" }).click();
  await s.check("reset taste confirm");
  await page.keyboard.press("Escape");
  await test.info().attach("sweep-signed-in.json", {
    body: JSON.stringify(s.problems, null, 2),
    contentType: "application/json",
  });
  expect(s.problems, JSON.stringify(s.problems, null, 2)).toEqual([]);
});
