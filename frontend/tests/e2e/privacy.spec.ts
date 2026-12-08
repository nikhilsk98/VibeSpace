/**
 * Two accounts on one browser (local stack, Auth emulator): a guest night moves only into the account that signs in
 * next; after sign-out nothing of that account is left on the device; the next account sees none of it, on screen
 * or on the server (Past matches and Saved are loaded from the API after a reload).
 */
import { expect, test, type Page } from "@playwright/test";
import {
  account,
  EMULATOR_FLOWS,
  key,
  prepare,
  resetServer,
  revealMatch,
  startGuest,
  tab,
  topTitle,
  watch,
} from "./helpers";

test.skip(!EMULATOR_FLOWS, "needs the Auth emulator");
test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

async function googleSignIn(page: Page, name: string): Promise<void> {
  await tab(page, "Profile").click();
  await page.getByRole("button", { name: "Sign in", exact: true }).first().click();
  const [popup] = await Promise.all([
    page.waitForEvent("popup"),
    page.getByRole("button", { name: "Continue with Google" }).click(),
  ]);
  await popup.waitForLoadState();
  await popup.getByRole("button", { name: /Add new account/i }).click();
  await popup.getByLabel(/Display name/i).fill(name);
  await popup.getByRole("textbox").first().fill(account(name).email);
  await popup.getByRole("button", { name: /Sign in with Google/i }).click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeHidden({ timeout: 15_000 });
  await expect(page.getByText(name)).toBeVisible();
}

async function signOut(page: Page): Promise<void> {
  await tab(page, "Profile").click();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByText("Guest", { exact: true })).toBeVisible();
}

/** What the device keeps for tonight (the persisted session store). */
async function stored(
  page: Page,
): Promise<{ swipes: number; match: string | null; seen: number; earlier: number }> {
  return page.evaluate(() => {
    const raw = JSON.parse(localStorage.getItem("vibespace-session") ?? "{}") as {
      state?: {
        swipes?: unknown[];
        seen?: unknown[];
        earlier?: unknown[];
        match?: { result?: { movie?: { title?: string } } };
      };
    };
    const s = raw.state ?? {};
    return {
      swipes: s.swipes?.length ?? 0,
      seen: s.seen?.length ?? 0,
      earlier: s.earlier?.length ?? 0,
      match: s.match?.result?.movie?.title ?? null,
    };
  });
}

async function expectAbsent(page: Page, titles: string[]): Promise<void> {
  for (const t of titles) await expect(page.getByText(t, { exact: true })).toHaveCount(0);
}

test("account B on the same browser never sees account A's night, saved list or matches", async ({
  page,
  context,
}) => {
  test.setTimeout(150_000);
  await prepare(context);
  const { errors } = watch(page);

  // a guest swipes, then signs in as A: the guest night moves to A
  await startGuest(page);
  const guestSuper = await topTitle(page);
  await key(page, "ArrowUp");
  const guestLike = await topTitle(page);
  await key(page, "ArrowRight");
  await googleSignIn(page, "Alex Rivera");

  // A swipes on and reveals a match
  await tab(page, "Swipe").click();
  const aLikes: string[] = [];
  for (let i = 0; i < 4; i++) {
    aLikes.push(await topTitle(page));
    await key(page, "ArrowRight");
  }
  await revealMatch(page);
  await expect.poll(async () => (await stored(page)).match, { timeout: 20_000 }).toBeTruthy();
  const aMatch = (await stored(page)).match;
  const aTitles = [guestSuper, guestLike, ...aLikes, aMatch as string];
  await page.goto("/matches");
  await expect(page.getByText(guestLike, { exact: true }).first()).toBeVisible();

  // sign-out leaves nothing of A on the device
  await signOut(page);
  expect(await stored(page)).toEqual({ swipes: 0, seen: 0, earlier: 0, match: null });
  await tab(page, "Matches").click();
  await expectAbsent(page, aTitles);

  // B signs in on the same browser: no A data on screen ...
  await googleSignIn(page, "Bo Chen");
  await tab(page, "Matches").click();
  await expectAbsent(page, aTitles);
  await page.getByRole("tab", { name: "Saved" }).click();
  await expectAbsent(page, aTitles);

  // ... and none on B's server account (Past matches and Saved come from the API after a reload)
  await page.reload();
  await tab(page, "Matches").click();
  await page.getByRole("tab", { name: "Saved" }).click();
  await expect(page.getByText("Nothing saved in guest mode")).toHaveCount(0);
  await expectAbsent(page, aTitles);
  expect(await stored(page)).toMatchObject({ swipes: 0, match: null });

  // A signs back in: A's own server data is still there
  await signOut(page);
  await googleSignInExisting(page, "Alex Rivera");
  await tab(page, "Matches").click();
  await page.getByRole("tab", { name: "Saved" }).click();
  await expect(page.getByText(guestSuper, { exact: true }).first()).toBeVisible();
  expect(errors).toEqual([]);
});

/** The emulator's popup lists accounts it already knows: pick A again. */
async function googleSignInExisting(page: Page, name: string): Promise<void> {
  await tab(page, "Profile").click();
  await page.getByRole("button", { name: "Sign in", exact: true }).first().click();
  const [popup] = await Promise.all([
    page.waitForEvent("popup"),
    page.getByRole("button", { name: "Continue with Google" }).click(),
  ]);
  await popup.waitForLoadState();
  await popup.getByText(account(name).email).first().click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeHidden({ timeout: 15_000 });
  await expect(page.getByText(name)).toBeVisible();
}
