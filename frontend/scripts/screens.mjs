// Screenshots of app routes on a phone (390x844) and a laptop (1440x900), for comparing with the design screens.
//   node scripts/screens.mjs --base http://127.0.0.1:8787 --out ~/screens/c1 [/ /mood /swipe ...]
// Each route may carry a name: "deck=/swipe". The tutorial is marked as seen unless --tutorial is given.
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "@playwright/test";

const args = process.argv.slice(2);
const opt = (name, fallback) => {
  const i = args.indexOf(name);
  if (i < 0) return fallback;
  const v = args[i + 1];
  args.splice(i, 2);
  return v;
};
const flag = (name) => {
  const i = args.indexOf(name);
  if (i < 0) return false;
  args.splice(i, 1);
  return true;
};
const base = opt("--base", "http://127.0.0.1:8787");
const out = opt("--out", "screens");
const wait = Number(opt("--wait", "1200"));
const tutorial = flag("--tutorial");
const routes = (args.length ? args : ["/", "/mood", "/swipe", "/matches", "/profile"]).map((r) => {
  const [name, path] = r.includes("=")
    ? r.split("=")
    : [r.replace(/\W+/g, "_").replace(/^_|_$/g, "") || "landing", r];
  return { name, path };
});
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const sizes = [
  {
    tag: "phone",
    viewport: { width: 390, height: 844 },
    isMobile: true,
    hasTouch: true,
    deviceScaleFactor: 2,
  },
  { tag: "laptop", viewport: { width: 1440, height: 900 }, deviceScaleFactor: 1 },
];
for (const size of sizes) {
  const { tag, ...ctxOpts } = size;
  const context = await browser.newContext({ ...ctxOpts, reducedMotion: "reduce" });
  await context.addInitScript((seen) => {
    if (seen)
      localStorage.setItem(
        "vibespace-settings",
        JSON.stringify({ state: { tutorialSeen: true }, version: 1 }),
      );
  }, !tutorial);
  const page = await context.newPage();
  for (const { name, path } of routes) {
    await page.goto(base + path, { waitUntil: "networkidle" });
    await page.waitForTimeout(wait);
    const file = join(out, `${name}_${tag}.png`);
    await page.screenshot({ path: file });
    console.log(file);
  }
  await context.close();
}
await browser.close();
