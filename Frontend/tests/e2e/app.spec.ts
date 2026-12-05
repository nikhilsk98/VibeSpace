import { expect, test } from "@playwright/test";
import { queue, signIn } from "./helpers";

const uid = () => `e2e-${Date.now()}-${Math.floor(Math.random() * 1e6)}`;

test("sign-in screen is shown to signed-out users", async ({ page }) => {
  await page.goto("/profile");
  await expect(page).toHaveURL(/\/sign-in$/);
  await expect(page.getByRole("heading", { name: "VibeSpace" })).toBeVisible();
});

test("start a session; 5 swipes change the deck; likes appear in the profile", async ({ page }) => {
  await signIn(page, uid(), "Alice");
  await page.getByText("Beast Mode").click();
  await page.getByRole("button", { name: "Start swiping" }).click();
  await expect(page).toHaveURL(/\/deck\//);
  await expect(page.getByTestId("top-card")).toBeVisible();
  const initial = await queue(page);
  expect(initial.length).toBeGreaterThanOrEqual(6);

  const liked: string[] = [];
  for (let i = 0; i < 5; i++) {
    const top = page.getByTestId("top-card");
    const title = (await top.getByRole("heading", { level: 2 }).textContent()) ?? "";
    liked.push(title.replace(/\s*\(\d{4}\)$/, ""));
    const before = await top.getAttribute("data-movie-id");
    if (i % 2 === 0) await page.keyboard.press("ArrowRight");
    else await page.getByRole("button", { name: /Like/ }).click();
    await expect(page.getByTestId("top-card")).not.toHaveAttribute("data-movie-id", before ?? "");
  }
  await expect(page.getByText(/5 swiped · 5 liked/)).toBeVisible();
  const after = await queue(page);
  // Not just the old queue minus the swiped cards: the session vector moved, so the server re-ranked.
  expect(after.slice(0, 5)).not.toEqual(initial.slice(5, 10));

  await page.getByRole("link", { name: "Profile" }).click();
  const likes = page.getByTestId("likes-list");
  await expect(likes).toBeVisible();
  for (const t of liked) await expect(likes).toContainText(t);
  await expect(page.getByRole("img", { name: /radar/ })).toBeVisible();
});

test("a room with 2 users shows results with each member's match", async ({ browser }) => {
  const ctxA = await browser.newContext();
  const ctxB = await browser.newContext();
  const a = await ctxA.newPage();
  const b = await ctxB.newPage();
  await signIn(a, uid(), "Alice");
  await signIn(b, uid(), "Bob");

  await a.getByRole("link", { name: "Rooms" }).click();
  await a.getByText("Cozy").click();
  await a.getByRole("button", { name: "Create room" }).click();
  const code = (await a.getByTestId("room-code").textContent())?.trim() ?? "";
  expect(code).toMatch(/^[A-Z0-9]{6}$/);

  await b.goto(`/join/${code}`);
  await expect(b.getByTestId("room-code")).toHaveText(code);
  await expect(a.getByTestId("room-members")).toContainText("2 members");

  for (const p of [a, b]) {
    for (let i = 0; i < 3; i++) {
      const before = await p.getByTestId("top-card").getAttribute("data-movie-id");
      await p.getByRole("button", { name: /Like/ }).click();
      await expect(p.getByTestId("top-card")).not.toHaveAttribute("data-movie-id", before ?? "");
    }
  }
  const results = a.getByTestId("room-results");
  await expect(results).toBeVisible();
  await expect(results.locator("li").first()).toContainText("fairness");
  await expect(results.locator("li").first().locator("li")).toHaveCount(2);
  await ctxA.close();
  await ctxB.close();
});

test("delete my data signs the user out", async ({ page }) => {
  await signIn(page, uid(), "Carol");
  await page.getByRole("link", { name: "Settings" }).click();
  await page.getByRole("button", { name: "Delete my data" }).click();
  await page.getByRole("button", { name: "Yes, delete" }).click();
  await expect(page).toHaveURL(/\/sign-in$/);
});
