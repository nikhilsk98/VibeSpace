// Lighthouse audit of the swipe deck page (performance, accessibility, best practices) on the local E2E stack.
// Starts the mock API, the Auth emulator and the E2E build if they are not running, signs in through the
// emulator in a persistent Chromium profile, opens a deck, then audits that URL in the same profile.
// Usage: npm run lighthouse  (writes .lighthouse/deck.json; fails if a score is below the targets)
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import lighthouse from "lighthouse";
import { chromium } from "@playwright/test";

const TARGETS = { performance: 0.9, accessibility: 0.9 };
const BASE = process.env.LH_BASE_URL ?? "http://127.0.0.1:4173";
const PORT = 9333;
const children = [];

async function up(url) {
  try {
    return (await fetch(url)).status < 500;
  } catch {
    return false;
  }
}

async function ensure(url, cmd) {
  if (await up(url)) return;
  const child = spawn(cmd, { shell: true, stdio: "ignore", detached: true });
  children.push(child);
  for (let i = 0; i < 240; i++) {
    if (await up(url)) return;
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error(`timed out waiting for ${url}`);
}

function stopAll() {
  for (const c of children) {
    try {
      process.kill(-c.pid);
    } catch {
      /* already stopped */
    }
  }
}

try {
  await ensure("http://127.0.0.1:8787/health", "node mock-api/server.mjs 8787");
  await ensure("http://127.0.0.1:9099", "npx firebase emulators:start --only auth --project demo-vibespace");
  if (!process.env.LH_BASE_URL) await ensure(BASE, "npm run build:e2e && npm run preview:e2e");

  const profile = mkdtempSync(join(tmpdir(), "vibespace-lh-"));
  const context = await chromium.launchPersistentContext(profile, {
    headless: true,
    args: [`--remote-debugging-port=${PORT}`],
  });
  const page = context.pages()[0] ?? (await context.newPage());
  await page.goto(`${BASE}/sign-in`);
  await page.waitForFunction(() => typeof window.__vibespaceTestSignIn === "function");
  await page.evaluate(() => window.__vibespaceTestSignIn("lighthouse-user", "Lighthouse"));
  await page.waitForURL(/\/mood$/);
  await page.getByText("Beast Mode").click();
  await page.getByRole("button", { name: "Start swiping" }).click();
  await page.waitForURL(/\/deck\//);
  const deckUrl = page.url();

  const result = await lighthouse(deckUrl, {
    port: PORT,
    output: "json",
    disableStorageReset: true,
    onlyCategories: ["performance", "accessibility", "best-practices"],
    formFactor: "mobile",
    screenEmulation: { mobile: true, width: 412, height: 915, deviceScaleFactor: 2.625, disabled: false },
    throttlingMethod: "simulate",
  });
  await context.close();
  const scores = Object.fromEntries(Object.entries(result.lhr.categories).map(([k, v]) => [k, v.score]));
  mkdirSync(".lighthouse", { recursive: true });
  writeFileSync(".lighthouse/deck.json", result.report);
  writeFileSync(
    ".lighthouse/scores.json",
    JSON.stringify({ url: deckUrl.replace(/deck\/.*/, "deck/<session>"), scores }, null, 2),
  );
  console.log("lighthouse (deck page, mobile):", JSON.stringify(scores));
  const failed = Object.entries(TARGETS).filter(([k, t]) => (scores[k] ?? 0) < t);
  if (failed.length) {
    console.error("below target:", failed.map(([k, t]) => `${k} ${scores[k]} < ${t}`).join(", "));
    process.exitCode = 1;
  }
} finally {
  stopAll();
}
