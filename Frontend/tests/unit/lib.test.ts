import { describe, expect, it } from "vitest";
import { ApiError } from "@/api/client";
import { readConfig } from "@/config";
import { DIMENSIONS, percent, topDimensions } from "@/lib/dna";
import { messageOf } from "@/lib/errors";
import { makeQueryClient, shouldRetry } from "@/lib/query";
import { radarPoint, RADAR_SIZE } from "@/lib/radar";
import { actionFromDrag, actionFromKey } from "@/lib/swipe";
import { dna } from "./fixtures";

describe("config", () => {
  it("falls back to the local demo setup", () => {
    const c = readConfig({});
    expect(c.apiBaseUrl).toBe("http://localhost:8787");
    expect(c.firebase.projectId).toBe("demo-vibespace");
    expect(c.authEmulatorHost).toBeNull();
  });
  it("reads production values and trims the base URL", () => {
    const c = readConfig({
      VITE_API_BASE_URL: "https://api.example.com//",
      VITE_FIREBASE_PROJECT_ID: "vibespace-mlops",
      VITE_FIREBASE_API_KEY: "k",
      VITE_FIREBASE_APP_ID: "a",
      VITE_FIREBASE_AUTH_EMULATOR_HOST: " 127.0.0.1:9099 ",
    });
    expect(c.apiBaseUrl).toBe("https://api.example.com");
    expect(c.firebase.authDomain).toBe("vibespace-mlops.firebaseapp.com");
    expect(c.authEmulatorHost).toBe("127.0.0.1:9099");
  });
});

describe("dna helpers", () => {
  it("has 12 dimensions and formats percentages with clipping", () => {
    expect(DIMENSIONS).toHaveLength(12);
    expect(percent(0.456)).toBe("46%");
    expect(percent(2)).toBe("100%");
    expect(percent(-1)).toBe("0%");
  });
  it("finds the strongest dimensions", () => {
    expect(topDimensions({ ...dna(0.1), humor: 0.9, romance: 0.8, pace: 0.7 })).toEqual([
      "humor",
      "romance",
      "pace",
    ]);
  });
});

describe("swipe mapping", () => {
  it("maps drags", () => {
    expect(actionFromDrag({ x: 200, y: 10 })).toBe("like");
    expect(actionFromDrag({ x: -200, y: 10 })).toBe("skip");
    expect(actionFromDrag({ x: 20, y: -200 })).toBe("love");
    expect(actionFromDrag({ x: 20, y: 20 })).toBeNull();
  });
  it("maps keys", () => {
    expect(actionFromKey("ArrowRight")).toBe("like");
    expect(actionFromKey("ArrowLeft")).toBe("skip");
    expect(actionFromKey("ArrowUp")).toBe("love");
    expect(actionFromKey("Enter")).toBeNull();
  });
});

describe("radar", () => {
  it("puts the first axis at the top and clips values", () => {
    const [x, y] = radarPoint(0, 1);
    expect(x).toBeCloseTo(RADAR_SIZE / 2);
    expect(y).toBeLessThan(RADAR_SIZE / 2);
    expect(radarPoint(3, 5)).toEqual(radarPoint(3, 1));
  });
});

describe("errors and retries", () => {
  it("builds user-facing messages", () => {
    expect(messageOf(new ApiError(404, "not here", "r"))).toBe("not here");
    expect(messageOf(new Error("boom"))).toBe("boom");
    expect(messageOf("x")).toBe("Something went wrong.");
  });
  it("retries only network and server errors", () => {
    expect(shouldRetry(0, new ApiError(404, "", "r"))).toBe(false);
    expect(shouldRetry(0, new ApiError(503, "", "r"))).toBe(true);
    expect(shouldRetry(2, new ApiError(503, "", "r"))).toBe(false);
    expect(makeQueryClient().getDefaultOptions().mutations?.retry).toBe(false);
  });
});
