import { defineConfig, devices } from "@playwright/test";

/**
 * E2E tests. Default: the local stack (built app in E2E mode + mock API + Firebase Auth emulator), started here.
 * E2E_BASE_URL=<url> runs the same specs against a deployed environment (staging or production), where sign-in
 * uses the test helper only if that environment runs the Auth emulator; otherwise the auth-dependent specs skip.
 */
const remote = process.env.E2E_BASE_URL;

export default defineConfig({
  testDir: "tests/e2e",
  timeout: 45_000,
  expect: { timeout: 10_000 },
  fullyParallel: false,
  workers: 1,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [["list"], ["html", { open: "never" }]] : "list",
  use: {
    baseURL: remote ?? "http://127.0.0.1:4173",
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    { name: "chromium", use: { ...devices["Desktop Chrome"] } },
    { name: "mobile", use: { ...devices["Pixel 7"] } },
  ],
  webServer: remote
    ? undefined
    : [
        { command: "node mock-api/server.mjs 8787", url: "http://127.0.0.1:8787/health", reuseExistingServer: !process.env.CI },
        {
          command: "npx firebase emulators:start --only auth --project demo-vibespace",
          url: "http://127.0.0.1:9099",
          reuseExistingServer: !process.env.CI,
          timeout: 120_000,
        },
        { command: "npm run build:e2e && npm run preview:e2e", url: "http://127.0.0.1:4173", reuseExistingServer: !process.env.CI, timeout: 120_000 },
      ],
});
