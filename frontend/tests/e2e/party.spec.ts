/**
 * Watch party with two people. (1) The host starts a party from the mood check and likes a movie, a guest joins
 * through the invite URL, finds that movie with its "Host liked this" badge and likes it too: everyone liked it, so
 * both land on "It's a group match!" without a reveal. (2) The guest passes on everything: once both are stuck the
 * host gets "No perfect match yet", starts a quick vote, both vote and both land on "The group voted!".
 * Local stack only: a deployment would keep the parties. The party state is polled every 2.5 s.
 */
import { expect, test, type Browser, type BrowserContext, type Page } from "@playwright/test";
import { prepare, REMOTE, resetServer, topCard, visible } from "./helpers";

test.skip(REMOTE, "creates parties on the server: local stack only");
test.beforeEach(async ({ baseURL }) => resetServer(baseURL ?? ""));

const POLL = 15_000; // a few 2.5 s polls

async function like(page: Page): Promise<string> {
  const card = topCard(page);
  await expect(card).toBeVisible();
  const id = (await card.getAttribute("data-movie-id")) ?? "";
  await visible(page.getByRole("button", { name: "Like", exact: true })).click();
  await expect(page.locator(`.mcard.top[data-movie-id="${id}"]`)).toHaveCount(0);
  return id;
}

async function pass(page: Page): Promise<string> {
  await expect(topCard(page)).toBeVisible();
  const id = (await topCard(page).getAttribute("data-movie-id")) ?? "";
  await visible(page.getByRole("button", { name: "Pass", exact: true })).click();
  await expect(page.locator(`.mcard.top[data-movie-id="${id}"]`)).toHaveCount(0);
  return id;
}

/** Mood check → Watch with friends → name → the room; returns the party code and the invite URL. */
async function host(page: Page): Promise<{ code: string; url: string }> {
  await page.goto("/mood");
  await page.getByRole("button", { name: "Cozy", exact: true }).click();
  await page.getByRole("button", { name: "Watch with friends" }).click();
  await expect(page).toHaveURL(/\/party\/new$/);
  await page.getByLabel("Your name").fill("Host");
  await page.getByRole("button", { name: "Start party" }).click();
  // "/party/new" matches "/party/<code>" too: wait for the real code
  await expect(page).toHaveURL(/\/party\/(?!new$)[^/]+$/);
  const url = page.url();
  const code = url.split("/party/")[1] ?? "";
  await expect(page.getByTestId("party-code")).toHaveText(code);
  await expect(topCard(page)).toBeVisible();
  return { code, url };
}

/** A second browser joins through the invite URL. */
async function join(
  browser: Browser,
  url: string,
  code: string,
): Promise<{ ctx: BrowserContext; guest: Page }> {
  const ctx = await browser.newContext();
  await prepare(ctx);
  const guest = await ctx.newPage();
  await guest.goto(url);
  await expect(guest.getByRole("heading", { name: `Join ${code}` })).toBeVisible();
  await guest.getByLabel("Your name").fill("Guest");
  await guest.getByRole("button", { name: "Join party" }).click();
  await expect(guest.getByRole("list", { name: "Members" })).toContainText("Host");
  await expect(topCard(guest)).toBeVisible();
  return { ctx, guest };
}

test("two people swipe together and both reach the group match", async ({ browser, page, context }) => {
  await prepare(context);
  const { code, url } = await host(page);
  // like before the guest joins: the guest's first deal then carries the movie with its badge (a deck dealt
  // earlier would hold the same movie without it, as both swipe the same mood)
  const liked = await like(page);

  const { ctx, guest } = await join(browser, url, code);
  try {
    await expect(page.getByRole("list", { name: "Members" })).toContainText("Guest", { timeout: POLL });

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

    // everyone liked it: the server sets the group match, the guest moves at once and the host on its next poll
    await expect(guest).toHaveURL(new RegExp(`/party/${code}/match$`));
    await expect(page).toHaveURL(new RegExp(`/party/${code}/match$`), { timeout: POLL });
    for (const p of [page, guest]) {
      await expect(p.getByRole("heading", { level: 1 })).toHaveText("It's a group match!");
      await expect(p.getByText("Everyone liked this")).toBeVisible();
      await expect(p.getByTestId("party-member-row")).toHaveCount(2);
    }
  } finally {
    await ctx.close();
  }
});

test("no perfect match: the host starts a quick vote and both reach the vote result", async ({
  browser,
  page,
  context,
}) => {
  test.setTimeout(180_000);
  await prepare(context);
  const { code, url } = await host(page);
  const { ctx, guest } = await join(browser, url, code);
  try {
    await expect(page.getByRole("list", { name: "Members" })).toContainText("Guest", { timeout: POLL });

    // the host likes a few and passes the rest; the guest passes on everything, the host's likes included
    const liked = new Set<string>();
    for (let i = 0; i < 16; i++) {
      if (i < 4) liked.add(await like(page));
      else await pass(page);
    }
    const passedLiked = new Set<string>();
    for (let i = 0; i < 16 || passedLiked.size < 1; i++) {
      const id = await pass(guest);
      if (liked.has(id)) passedLiked.add(id);
      if (i > 40) break;
    }
    expect(passedLiked.size).toBeGreaterThan(0); // the guest did turn down a movie the host liked

    // both are stuck (15 swipes each): the host is offered a compromise or a vote, the guest waits
    const prompt = page.getByRole("region", { name: "No perfect match yet" });
    await expect(prompt).toBeVisible({ timeout: POLL });
    await expect(guest.getByRole("region", { name: "No perfect match yet" })).toContainText(
      "Waiting for the host",
      { timeout: POLL },
    );
    await prompt.getByRole("button", { name: "Start a quick vote" }).click();

    const hostVote = page.getByRole("region", { name: "Quick vote" });
    const guestVote = guest.getByRole("region", { name: "Quick vote" });
    await expect(hostVote).toBeVisible();
    await expect(guestVote).toBeVisible({ timeout: POLL });
    await expect(hostVote.getByRole("button")).not.toHaveCount(0);

    await hostVote.getByRole("button").first().click();
    await expect(hostVote.getByRole("button").first()).toHaveAttribute("aria-pressed", "true");
    await expect(hostVote.getByRole("status")).toHaveText("1 of 2 voted");
    await guestVote.getByRole("button").first().click();

    await expect(guest).toHaveURL(new RegExp(`/party/${code}/match$`), { timeout: POLL });
    await expect(page).toHaveURL(new RegExp(`/party/${code}/match$`), { timeout: POLL });
    for (const p of [page, guest]) {
      await expect(p.getByRole("heading", { level: 1 })).toHaveText("The group voted!");
      await expect(p.getByTestId("party-member-row")).toHaveCount(2);
    }
  } finally {
    await ctx.close();
  }
});
