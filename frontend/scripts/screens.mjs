// Screenshots of app routes on a phone (390x844) and a laptop (1440x900), for comparing with the design screens.
//   node scripts/screens.mjs --base http://127.0.0.1:8787 --out ~/screens/c1 [/ /mood /swipe ...]
// Each route may carry a name: "deck=/swipe". The tutorial is marked as seen unless --tutorial is given.
// YouTube is stubbed (scripts/youtube-stub.mjs) unless --yt real.
import { mkdirSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { installYouTubeStub } from "./youtube-stub.mjs";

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
// --motion: no reduced-motion emulation (trailers autoplay); --yt play|block|real: the YouTube stub (default play)
const motion = flag("--motion");
const yt = opt("--yt", "play");
// --theme light|dark: the app theme (default dark)
const theme = opt("--theme", "dark");
// "name=/path|click:<selector>|key:<Key>|wait:<ms>|fill:<selector>=<text>" (actions run after the page loads)
const routes = (args.length ? args : ["/", "/mood", "/swipe", "/matches", "/profile"]).map((r) => {
  const [head = "/", ...actions] = r.split("|");
  const eq = head.indexOf("=");
  const name = eq > 0 ? head.slice(0, eq) : head.replace(/\W+/g, "_").replace(/^_|_$/g, "") || "landing";
  const path = eq > 0 ? head.slice(eq + 1) : head;
  return { name, path, actions };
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
  // a fresh browser context per route: every screen starts from an empty session
  for (const { name, path, actions } of routes) {
    const context = await browser.newContext({
      ...ctxOpts,
      reducedMotion: motion ? "no-preference" : "reduce",
    });
    if (yt !== "real") await installYouTubeStub(context, { mode: yt });
    await context.addInitScript(
      ([seen, t]) => {
        localStorage.setItem(
          "vibespace-settings",
          JSON.stringify({ state: { tutorialSeen: seen, theme: t }, version: 1 }),
        );
      },
      [!tutorial, theme],
    );
    const page = await context.newPage();
    await page.goto(base + path, { waitUntil: "networkidle" });
    await page.waitForTimeout(wait);
    for (const action of actions) {
      const [kind, ...rest] = action.split(":");
      const value = rest.join(":");
      if (kind === "click") await page.locator(value).first().click();
      else if (kind === "key") await page.keyboard.press(value);
      else if (kind === "wait") await page.waitForTimeout(Number(value));
      else if (kind === "fill") {
        const [sel, text] = value.split("=");
        await page
          .locator(sel)
          .first()
          .fill(text ?? "");
      }
      await page.waitForTimeout(400);
    }
    const file = join(out, `${name}_${tag}.png`);
    await page.screenshot({ path: file });
    console.log(file);
    await context.close();
  }
}
await browser.close();
