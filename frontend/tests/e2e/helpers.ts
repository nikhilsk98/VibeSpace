/**
 * Shared steps for the E2E specs. Every test starts on a clean server (`/__e2e/reset`, local stack only) with the
 * YouTube embed stubbed (scripts/youtube-stub.mjs) and the tutorial marked as seen unless a test wants it.
 */
import { expect, type BrowserContext, type Locator, type Page } from "@playwright/test";
import { installYouTubeStub } from "../../scripts/youtube-stub.mjs";

export const REMOTE = !!process.env.E2E_BASE_URL;
/** Sign-in flows need the Auth emulator: always on the local stack, on a deployment only with E2E_EMULATOR=1. */
export const EMULATOR_FLOWS = !REMOTE || process.env.E2E_EMULATOR === "1";
export const EMULATOR = "http://127.0.0.1:9099";
/**
 * A deployment is not reset between tests, so accounts made by one run (or the other device project) must not meet
 * the next: on a remote stack each worker signs in with its own suffix ("alex.rivera+k3x9@example.com").
 */
export const RUN = REMOTE ? Math.random().toString(36).slice(2, 7) : "";
export function account(name: string): { uid: string; email: string } {
  const base = name.toLowerCase().replace(/\s+/g, ".");
  return {
    uid: base.replace(/\./g, "-") + (RUN ? `-${RUN}` : ""),
    email: `${base}${RUN ? `+${RUN}` : ""}@example.com`,
  };
}
export const PROJECT = "demo-vibespace";

export async function prepare(
  context: BrowserContext,
  {
    yt = "play",
    tutorial = false,
    speed = 1,
  }: { yt?: "play" | "block"; tutorial?: boolean; speed?: number } = {},
): Promise<void> {
  await installYouTubeStub(context, { mode: yt, speed });
  if (!tutorial)
    await context.addInitScript(() => {
      if (!localStorage.getItem("vibespace-settings"))
        localStorage.setItem(
          "vibespace-settings",
          JSON.stringify({ state: { tutorialSeen: true }, version: 1 }),
        );
    });
}

/** Forget the server's accounts and the emulator's users (local stack only). */
export async function resetServer(baseURL: string): Promise<void> {
  if (REMOTE) return;
  await fetch(`${baseURL}/__e2e/reset`, { method: "POST" });
  await fetch(`${EMULATOR}/emulator/v1/projects/${PROJECT}/accounts`, { method: "DELETE" });
}

/** A visible element among the phone and laptop variants of the same control. */
export function visible(locator: Locator): Locator {
  return locator.filter({ visible: true }).first();
}

export function tab(page: Page, name: "Swipe" | "Matches" | "Profile"): Locator {
  return visible(page.getByRole("link", { name, exact: true }));
}

export function topCard(page: Page): Locator {
  return page.locator(".mcard.top");
}

export async function topTitle(page: Page): Promise<string> {
  return ((await topCard(page).locator("h2, h3").first().textContent()) ?? "").trim();
}

/** Landing → Find my movie → pick moods → Start swiping → the deck with a card. */
export async function startGuest(page: Page, moods: string[] = ["Cozy"]): Promise<void> {
  await page.goto("/");
  await page.getByRole("link", { name: "Find my movie" }).click();
  await expect(page).toHaveURL(/\/mood$/);
  for (const m of moods) await page.getByRole("button", { name: m, exact: true }).click();
  await page.getByRole("button", { name: "Start swiping" }).click();
  await expect(page).toHaveURL(/\/swipe$/);
  await expect(topCard(page)).toBeVisible();
}

/** Drag the top card past the swipe threshold. */
export async function drag(page: Page, dir: "left" | "right" | "up" | "down"): Promise<void> {
  const box = await topCard(page).boundingBox();
  if (!box) throw new Error("no top card");
  const x = box.x + box.width / 2;
  const y = box.y + box.height / 2;
  const moves: Record<typeof dir, [number, number]> = {
    left: [-220, 0],
    right: [220, 0],
    up: [0, -240],
    down: [0, 240],
  };
  const [dx, dy] = moves[dir];
  await page.mouse.move(x, y);
  await page.mouse.down();
  for (let i = 1; i <= 8; i++) await page.mouse.move(x + (dx * i) / 8, y + (dy * i) / 8);
  await page.mouse.up();
}

/** Swipe with the arrow keys (the deck listens on the window). */
export async function key(
  page: Page,
  k: "ArrowLeft" | "ArrowRight" | "ArrowUp" | "ArrowDown",
): Promise<void> {
  const before = await topTitle(page);
  await page.keyboard.press(k);
  if (k !== "ArrowDown") await expect.poll(() => topTitle(page)).not.toBe(before);
}

/** The meter pill opens a sheet with "Reveal my match now" (the laptop panel has the same button). */
export async function revealMatch(page: Page): Promise<void> {
  await visible(page.getByRole("button", { name: /^Taste read \d+%, open the taste meter$/ })).click();
  await page.getByRole("dialog").getByRole("button", { name: "Reveal my match now" }).click();
  await expect(page).toHaveURL(/\/match$/);
}

/** Console errors and failed requests, so a spec can assert a clean run. */
export function watch(page: Page): { errors: string[] } {
  const errors: string[] = [];
  page.on("console", (m) => {
    if (m.type() === "error") errors.push(m.text());
  });
  page.on("pageerror", (e) => errors.push(String(e)));
  return { errors };
}

/** Sign in through the emulator without the popup (the app's E2E hook; the popup itself is covered in signed-in). */
export async function testSignIn(page: Page, name: string): Promise<void> {
  await page.waitForFunction(() => typeof window.__vibespaceTestSignIn === "function");
  const { uid } = account(name);
  await page.evaluate(([u, n]) => window.__vibespaceTestSignIn?.(u, n), [uid, name] as const);
  await expect(visible(page.getByRole("link", { name: "Profile" }))).toBeVisible();
  await page.waitForTimeout(500);
}
