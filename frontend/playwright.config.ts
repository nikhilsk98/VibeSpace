import { defineConfig, devices } from "@playwright/test";

/**
 * E2E tests. Default: the local stack, started here: the Firebase Auth emulator and the real FastAPI app on
 * in-memory fakes serving the production build (one URL, as in production). E2E_BASE_URL=<url> runs the same specs
 * against a deployed environment (staging or production); specs that need the Auth emulator skip there.
 */
const remote = process.env.E2E_BASE_URL;
const port = process.env.E2E_PORT ?? "8787";

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 60_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: remote ?? `http://127.0.0.1:${port}`,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "phone", use: { ...devices["Pixel 7"], viewport: { width: 390, height: 844 } } },
    { name: "laptop", use: { ...devices["Desktop Chrome"], viewport: { width: 1440, height: 900 } } },
  ],
  webServer: remote
    ? undefined
    : [
        {
          command: "npx firebase emulators:start --only auth --project demo-vibespace",
          url: "http://127.0.0.1:9099",
          reuseExistingServer: true,
          timeout: 120_000,
        },
        {
          command: "npm run build && node scripts/e2e-server.mjs",
          url: `http://127.0.0.1:${port}/api/health`,
          reuseExistingServer: !process.env.CI,
          timeout: 180_000,
        },
      ],
});
