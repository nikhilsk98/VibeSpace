import { expect, type Page } from "@playwright/test";

/** Sign in as a test Google user through the Auth emulator (the app exposes the helper only in emulator mode). */
export async function signIn(page: Page, uid: string, name: string): Promise<void> {
  await page.goto("/sign-in");
  await expect(page.getByRole("button", { name: "Continue with Google" })).toBeEnabled();
  await page.waitForFunction(() => typeof window.__vibespaceTestSignIn === "function");
  await page.evaluate(
    async ({ u, n }) => {
      if (!window.__vibespaceTestSignIn) throw new Error("test sign-in helper missing");
      await window.__vibespaceTestSignIn(u, n);
    },
    { u: uid, n: name },
  );
  await expect(page).toHaveURL(/\/mood$/);
}

export async function queue(page: Page): Promise<string[]> {
  const raw = await page.getByLabel("Swipe deck").getAttribute("data-queue");
  return (raw ?? "").split(",").filter(Boolean);
}
