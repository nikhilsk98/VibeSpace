/**
 * Signed-in flows on the Firebase Auth emulator (local stack only): Google through the emulator's sign-in popup and
 * the passwordless email link (the link is read from the emulator, as a person would open it from their inbox).
 * Checks that the guest's night moves to the account, that Saved and the settings live on the account, and sign-out.
 */
import { expect, test, type Page } from "@playwright/test";
import {
  EMULATOR,
  PROJECT,
  EMULATOR_FLOWS,
  key,
  prepare,
  resetServer,
  startGuest,
  tab,
  topTitle,
  visible,
  watch,
} from "./helpers";

test.skip(!EMULATOR_FLOWS, "needs the Auth emulator");
test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

async function openSignIn(page: Page): Promise<void> {
  await tab(page, "Profile").click();
  await page.getByRole("button", { name: "Sign in", exact: true }).first().click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeVisible();
}

/** "Continue with Google" → the emulator's popup → a new test account. */
async function googleSignIn(page: Page, name: string): Promise<void> {
  await openSignIn(page);
  const [popup] = await Promise.all([
    page.waitForEvent("popup"),
    page.getByRole("button", { name: "Continue with Google" }).click(),
  ]);
  await popup.waitForLoadState();
  await popup.getByRole("button", { name: /Add new account/i }).click();
  await popup.getByLabel(/Display name/i).fill(name);
  // the emulator's form: Email is the first text field (its label is not tied to the input)
  await popup
    .getByRole("textbox")
    .first()
    .fill(`${name.toLowerCase().replace(/\s+/g, ".")}@example.com`);
  await popup.getByRole("button", { name: /Sign in with Google/i }).click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeHidden({ timeout: 15_000 });
}

async function emailLink(email: string): Promise<string> {
  const res = await fetch(`${EMULATOR}/emulator/v1/projects/${PROJECT}/oobCodes`);
  const { oobCodes } = (await res.json()) as {
    oobCodes: { email: string; oobCode: string; oobLink: string; requestType: string }[];
  };
  const code = oobCodes.reverse().find((c) => c.email === email && c.requestType === "EMAIL_SIGNIN");
  if (!code) throw new Error(`no sign-in link for ${email}`);
  // what the hosted action page does: back to the continue URL with the code
  const link = new URL(code.oobLink);
  const back = new URL(link.searchParams.get("continueUrl") ?? "");
  for (const k of ["mode", "oobCode", "apiKey", "lang"]) {
    const v = link.searchParams.get(k);
    if (v) back.searchParams.set(k, v);
  }
  return back.toString();
}

test("Google sign-in keeps the guest's night, saves to the account and signs out", async ({
  page,
  context,
}) => {
  await prepare(context);
  const { errors } = watch(page);
  await startGuest(page);
  const superliked = await topTitle(page);
  await key(page, "ArrowUp");
  const liked = await topTitle(page);
  await key(page, "ArrowRight");

  await googleSignIn(page, "Alex Rivera");
  await expect(page.getByText("Alex Rivera")).toBeVisible();
  await expect(page.getByText("alex.rivera@example.com")).toBeVisible();

  // tonight came along; the super like is saved on the account
  await tab(page, "Matches").click();
  await expect(page.getByText("You're in guest mode.")).toHaveCount(0);
  await expect(page.getByText(liked, { exact: true }).first()).toBeVisible();
  await page.getByRole("tab", { name: "Saved" }).click();
  await expect(page.getByText(superliked, { exact: true }).first()).toBeVisible();

  // settings live on the account: they come back after a reload
  await tab(page, "Profile").click();
  const service = page.getByRole("group", { name: "My streaming services" }).getByRole("button").first();
  const name = (await service.textContent())?.trim() ?? "";
  await service.click();
  await expect(service).toHaveAttribute("aria-pressed", "true");
  await page.getByRole("button", { name: "Light" }).click();
  await page.waitForTimeout(500);
  await page.evaluate(() => localStorage.removeItem("vibespace-settings"));
  await page.reload();
  await expect(page.getByText("Alex Rivera")).toBeVisible();
  await expect(
    page.getByRole("group", { name: "My streaming services" }).getByRole("button", { name, exact: true }),
  ).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");

  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByText("Guest", { exact: true })).toBeVisible();
  expect(errors).toEqual([]);
});

test("an email link signs in on the same device and asks for the email on another", async ({
  page,
  context,
}) => {
  await prepare(context);
  const { errors } = watch(page);
  await startGuest(page);
  await key(page, "ArrowRight");

  await openSignIn(page);
  const email = "sam.lee@example.com";
  await page.getByLabel("Email").fill(email);
  await page.getByRole("button", { name: "Email me a sign-in link" }).click();
  await expect(
    page.getByRole("status").filter({ hasText: `Link sent. Check your inbox at ${email}.` }),
  ).toBeVisible();

  // same device: the saved email finishes the sign-in, back to the deck
  await page.goto(await emailLink(email));
  await expect(page).toHaveURL(/\/swipe$/, { timeout: 15_000 });
  await tab(page, "Profile").click();
  await expect(page.getByText(email).first()).toBeVisible();
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByText("Guest", { exact: true })).toBeVisible();

  // another device: no saved email, so the page asks for it
  await openSignIn(page);
  await page.getByLabel("Email").fill(email);
  await page.getByRole("button", { name: "Email me a sign-in link" }).click();
  await expect(page.getByText(/Link sent/)).toBeVisible();
  const link = await emailLink(email);
  await page.evaluate(() => localStorage.removeItem("vibespace-email-for-signin"));
  await page.goto(link);
  await expect(page.getByRole("heading", { name: "Confirm your email" })).toBeVisible();
  await page.getByLabel("Email").fill(email);
  await page.getByRole("button", { name: "Finish signing in" }).click();
  await expect(page).toHaveURL(/\/(swipe|mood)$/, { timeout: 15_000 });

  // a used link explains itself once the email is given
  await page.goto(link);
  await page.getByLabel("Email").fill(email);
  await page.getByRole("button", { name: "Finish signing in" }).click();
  await expect(page.getByRole("alert")).toContainText("expired or was already used");
  expect(errors.filter((e) => !/400|INVALID_OOB_CODE/.test(e))).toEqual([]);
});

test("Matches → Saved asks guests to sign in", async ({ page, context }) => {
  await prepare(context);
  await page.goto("/matches");
  await page.getByRole("tab", { name: "Saved" }).click();
  await expect(page.getByText("Nothing saved in guest mode")).toBeVisible();
  await visible(page.getByRole("tabpanel").getByRole("button", { name: "Sign in" })).click();
  await expect(page.getByRole("dialog", { name: "Sign in to VibeSpace" })).toBeVisible();
  await page.getByRole("button", { name: "Not now, keep guest mode" }).click();
  await expect(page.getByRole("dialog")).toHaveCount(0);
});
