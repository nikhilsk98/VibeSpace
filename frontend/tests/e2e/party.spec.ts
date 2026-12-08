/**
 * Watch party with two people: the host starts a party from the mood check, a guest joins through the invite URL,
 * the guest finds the movie the host liked (its "Host liked this" badge), likes it too, the host reveals the group
 * pick and both land on the match screen. Local stack only: a deployment would keep the parties.
 */
import { expect, test, type Page } from "@playwright/test";
import { prepare, REMOTE, resetServer, topCard, visible } from "./helpers";

test.skip(REMOTE, "creates parties on the server: local stack only");
test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

async function like(page: Page): Promise<string> {
  const card = topCard(page);
  await expect(card).toBeVisible();
  const id = (await card.getAttribute("data-movie-id")) ?? "";
  await visible(page.getByRole("button", { name: "Like", exact: true })).click();
  await expect(page.locator(`.mcard.top[data-movie-id="${id}"]`)).toHaveCount(0);
  return id;
}

async function pass(page: Page): Promise<void> {
  const id = (await topCard(page).getAttribute("data-movie-id")) ?? "";
  await visible(page.getByRole("button", { name: "Pass", exact: true })).click();
  await expect(page.locator(`.mcard.top[data-movie-id="${id}"]`)).toHaveCount(0);
}

test("two people swipe together and both reach the group match", async ({ browser, page, context }) => {
  await prepare(context);
  await page.goto("/mood");
  await page.getByRole("button", { name: "Cozy", exact: true }).click();
  await page.getByRole("button", { name: "Watch with friends" }).click();
  await expect(page).toHaveURL(/\/party\/new$/);
  await page.getByLabel("Your name").fill("Host");
  await page.getByRole("button", { name: "Start party" }).click();
  await expect(page).toHaveURL(/\/party\/[^/]+$/);
  const url = page.url();
  const code = url.split("/party/")[1] ?? "";
  await expect(page.getByTestId("party-code")).toHaveText(code);

  const guestContext = await browser.newContext();
  await prepare(guestContext);
  const guest = await guestContext.newPage();
  try {
    await guest.goto(url);
    await expect(guest.getByRole("heading", { name: `Join ${code}` })).toBeVisible();
    await guest.getByLabel("Your name").fill("Guest");
    await guest.getByRole("button", { name: "Join party" }).click();
    await expect(guest.getByRole("list", { name: "Members" })).toContainText("Host");
    await expect(page.getByRole("list", { name: "Members" })).toContainText("Guest");

    const liked = await like(page);

    // the guest passes until the host's movie comes up with its badge, then likes it
    let found = false;
    for (let i = 0; i < 30 && !found; i++) {
      await expect(topCard(guest)).toBeVisible();
      if ((await topCard(guest).getAttribute("data-movie-id")) === liked) {
        await expect(topCard(guest).getByTestId("liked-by")).toHaveText(/Host liked this/);
        await like(guest);
        found = true;
      } else {
        await pass(guest);
      }
    }
    expect(found).toBe(true);

    await visible(page.getByRole("button", { name: "Reveal group pick" })).click();
    await expect(page).toHaveURL(new RegExp(`/party/${code}/match$`));
    await expect(guest).toHaveURL(new RegExp(`/party/${code}/match$`), { timeout: 15_000 });
    for (const p of [page, guest]) {
      await expect(p.getByRole("heading", { level: 1 })).toHaveText(/group match|compromise|voted/);
      await expect(p.getByTestId("party-member-row")).toHaveCount(2);
    }
  } finally {
    await guestContext.close();
  }
});
