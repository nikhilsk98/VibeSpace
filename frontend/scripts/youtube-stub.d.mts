import type { BrowserContext, Page } from "@playwright/test";

/** Route the YouTube embeds of `context` to the stub (see youtube-stub.mjs). */
export function installYouTubeStub(
  context: BrowserContext | Page,
  options?: { mode?: "play" | "block"; readyMs?: number; speed?: number },
): Promise<void>;
