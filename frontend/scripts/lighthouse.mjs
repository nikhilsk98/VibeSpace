// Lighthouse audit of the swipe deck (performance, accessibility, best practices; mobile, simulated throttling).
// Default target: the local E2E stack (the real API on in-memory fakes serving the production build, started here if
// it is not running). LH_BASE_URL=<url> audits a deployed environment instead. The deck is opened as a guest with a
// mood picked (the guest's night lives in localStorage), in a persistent Chromium profile that Lighthouse reuses.
// Usage: npm run lighthouse  (writes .lighthouse/deck.json and scores.json; fails if a score is below the targets)
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import lighthouse from "lighthouse";
import { chromium } from "@playwright/test";

const TARGETS = { performance: 0.9, accessibility: 0.9 };
const BASE = (process.env.LH_BASE_URL ?? "http://127.0.0.1:8787").replace(/\/$/, "");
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
  for (let i = 0; i < 360; i++) {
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
  if (!process.env.LH_BASE_URL)
    await ensure(`${BASE}/api/health`, "npm run build && node scripts/e2e-server.mjs");

  const profile = mkdtempSync(join(tmpdir(), "vibespace-lh-"));
  const context = await chromium.launchPersistentContext(profile, {
    headless: true,
    args: [`--remote-debugging-port=${PORT}`],
  });
  const page = context.pages()[0] ?? (await context.newPage());
  await page.goto(`${BASE}/mood`);
  await page.evaluate(() => {
    localStorage.setItem("vibespace-settings", JSON.stringify({ state: { tutorialSeen: true }, version: 1 }));
  });
  await page.reload();
  await page.getByRole("button", { name: /Cozy/ }).click();
  await page.locator(".cta").first().click();
  await page.waitForURL(/\/swipe$/);
  await page.locator(".mcard.top").waitFor();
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
  writeFileSync(".lighthouse/scores.json", JSON.stringify({ url: deckUrl, scores }, null, 2));
  console.log("lighthouse (deck page, mobile):", JSON.stringify(scores));
  const failed = Object.entries(TARGETS).filter(([k, t]) => (scores[k] ?? 0) < t);
  if (failed.length) {
    console.error("below target:", failed.map(([k, t]) => `${k} ${scores[k]} < ${t}`).join(", "));
    process.exitCode = 1;
  }
} finally {
  stopAll();
}
