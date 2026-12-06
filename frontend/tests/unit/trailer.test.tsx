import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { useRef } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CardTrailer } from "@/components/CardTrailer";
import { LAPTOP, REDUCED_MOTION } from "@/hooks/useMedia";
import { START_TIMEOUT_MS, useYouTube } from "@/hooks/useYouTube";
import { HANDSHAKE_MS } from "@/lib/youtube";
import Details from "@/pages/Details";
import { freshSession, useSession } from "@/store/session";
import { useSettings } from "@/store/settings";
import { useUi } from "@/store/ui";
import { at, card, renderAt } from "./fixtures";
import { media } from "./setup";

type Events = {
  onReady?: (e: unknown) => void;
  onStateChange?: (e: unknown) => void;
  onError?: (e: unknown) => void;
};
interface Fake {
  opts: { videoId: string; host?: string; playerVars?: Record<string, unknown>; events?: Events };
  playVideo: ReturnType<typeof vi.fn>;
  pauseVideo: ReturnType<typeof vi.fn>;
  mute: ReturnType<typeof vi.fn>;
  unMute: ReturnType<typeof vi.fn>;
  seekTo: ReturnType<typeof vi.fn>;
  destroy: ReturnType<typeof vi.fn>;
  getCurrentTime: () => number;
}
let players: Fake[] = [];

function installYT() {
  players = [];
  window.YT = {
    Player: vi.fn(function (this: Fake, _el: HTMLElement, opts: Fake["opts"]) {
      Object.assign(this, {
        opts,
        playVideo: vi.fn(),
        pauseVideo: vi.fn(),
        mute: vi.fn(),
        unMute: vi.fn(),
        seekTo: vi.fn(),
        destroy: vi.fn(),
        stopVideo: vi.fn(),
        isMuted: () => true,
        getCurrentTime: () => 12,
      });
      players.push(this);
    }) as never,
    PlayerState: { ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3, CUED: 5 },
  };
}

function fire(p: Fake | undefined, name: keyof Events, data?: number) {
  act(() => p?.opts.events?.[name]?.({ target: p, data }));
}

beforeEach(() => {
  installYT();
  useSettings.setState({ autoplay: true, sound: false });
  useUi.setState({ cardSound: null });
});
afterEach(() => {
  delete window.YT;
  vi.useRealTimers();
});

describe("CardTrailer", () => {
  it("autoplays muted on youtube-nocookie and shows the pause chip once playing", async () => {
    render(<CardTrailer card={card(1)} />);
    await waitFor(() => expect(players).toHaveLength(1));
    const p = players[0];
    expect(p?.opts.host).toBe("https://www.youtube-nocookie.com");
    expect(p?.opts.videoId).toBe("yt1");
    expect(p?.opts.playerVars).toMatchObject({ mute: 1, playsinline: 1, controls: 0 });
    expect(screen.getByTestId("card-trailer")).toHaveAttribute("data-state", "loading");
    fire(p, "onReady");
    expect(p?.mute).toHaveBeenCalled();
    expect(p?.playVideo).toHaveBeenCalled();
    fire(p, "onStateChange", 1);
    expect(screen.getByTestId("card-trailer")).toHaveClass("on");
    const chip = screen.getByRole("button", { name: "Trailer playing, muted. Pause the Movie 1 trailer" });
    expect(chip).toHaveTextContent("Trailer playing, muted");
    fireEvent.click(chip);
    expect(p?.pauseVideo).toHaveBeenCalled();
    fire(p, "onStateChange", 2);
    fireEvent.click(screen.getByRole("button", { name: "Play trailer for Movie 1" }));
    expect(p?.playVideo).toHaveBeenCalledTimes(2);
    fire(p, "onStateChange", 0);
    expect(p?.seekTo).toHaveBeenCalledWith(0, true);
  });

  it("a sound button unmutes the card trailer and keeps sound on for the next card", async () => {
    Object.defineProperty(navigator, "userActivation", {
      value: { hasBeenActive: true },
      configurable: true,
    });
    const { unmount } = render(<CardTrailer card={card(1)} />);
    await waitFor(() => expect(players).toHaveLength(1));
    const p = players[0];
    expect(screen.queryByRole("button", { name: /Turn sound/ })).toBeNull();
    fire(p, "onReady");
    fire(p, "onStateChange", 1);
    expect(p?.unMute).not.toHaveBeenCalled();
    const on = screen.getByRole("button", { name: "Turn sound on for the Movie 1 trailer" });
    expect(on).toHaveAttribute("aria-pressed", "false");
    fireEvent.click(on);
    expect(p?.unMute).toHaveBeenCalled();
    expect(useUi.getState().cardSound).toBe(true);
    expect(useSettings.getState().sound).toBe(false);
    expect(
      screen.getByRole("button", { name: "Trailer playing. Pause the Movie 1 trailer" }),
    ).toBeInTheDocument();
    unmount();

    render(<CardTrailer card={card(3)} />);
    await waitFor(() => expect(players).toHaveLength(2));
    const next = players[1];
    fire(next, "onReady");
    expect(next?.unMute).toHaveBeenCalled();
    fire(next, "onStateChange", 1);
    fireEvent.click(screen.getByRole("button", { name: "Turn sound off for the Movie 3 trailer" }));
    expect(next?.mute).toHaveBeenCalledTimes(2);
    expect(useUi.getState().cardSound).toBe(false);
    Reflect.deleteProperty(navigator, "userActivation");
  });

  it("shows the sound button on laptops as well as phones", async () => {
    media.add(LAPTOP);
    render(<CardTrailer card={card(1)} />);
    await waitFor(() => expect(players).toHaveLength(1));
    fire(players[0], "onReady");
    fire(players[0], "onStateChange", 1);
    expect(screen.getByRole("button", { name: "Turn sound on for the Movie 1 trailer" })).toBeInTheDocument();
  });

  it("keeps the poster when the video cannot play", async () => {
    render(<CardTrailer card={card(3)} />);
    await waitFor(() => expect(players).toHaveLength(1));
    fire(players[0], "onError", 150);
    expect(screen.getByTestId("card-trailer")).toHaveAttribute("data-state", "failed");
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("keeps the poster when YouTube is blocked (the embed never answers)", async () => {
    delete window.YT;
    vi.useFakeTimers();
    render(<CardTrailer card={card(5)} />);
    await act(async () => {
      vi.advanceTimersByTime(1);
      await Promise.resolve();
    });
    expect(document.querySelector("iframe")?.src).toContain("youtube-nocookie.com/embed/");
    act(() => vi.advanceTimersByTime(HANDSHAKE_MS + 1));
    expect(screen.getByTestId("card-trailer")).toHaveAttribute("data-state", "failed");
    vi.useRealTimers();
  });

  it("starts the autoplay trailer once the browser is idle", async () => {
    let idle: (() => void) | undefined;
    const cancel = vi.fn();
    Object.assign(window, {
      requestIdleCallback: vi.fn((cb: () => void) => {
        idle = cb;
        return 7;
      }),
      cancelIdleCallback: cancel,
    });
    const { unmount } = render(<CardTrailer card={card(9)} />);
    await act(async () => {
      await Promise.resolve();
    });
    expect(players).toHaveLength(0);
    act(() => idle?.());
    await waitFor(() => expect(players).toHaveLength(1));
    unmount();
    expect(cancel).toHaveBeenCalledWith(7);
    Object.assign(window, { requestIdleCallback: undefined, cancelIdleCallback: undefined });
  });

  it("waits for a tap when autoplay is off or motion is reduced", async () => {
    useSettings.setState({ autoplay: false });
    const { unmount } = render(<CardTrailer card={card(7)} />);
    expect(players).toHaveLength(0);
    fireEvent.click(screen.getByRole("button", { name: "Play trailer for Movie 7" }));
    await waitFor(() => expect(players).toHaveLength(1));
    unmount();
    expect(players[0]?.destroy).toHaveBeenCalled();
    useSettings.setState({ autoplay: true });
    media.add(REDUCED_MOTION);
    render(<CardTrailer card={card(9)} />);
    expect(screen.getByRole("button", { name: "Play trailer for Movie 9" })).toBeInTheDocument();
    expect(players).toHaveLength(1);
  });

  it("shows the play chip when the browser refuses autoplay", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<CardTrailer card={card(11)} />);
    await waitFor(() => expect(players).toHaveLength(1));
    fire(players[0], "onReady");
    act(() => {
      vi.advanceTimersByTime(START_TIMEOUT_MS + 10);
    });
    expect(screen.getByTestId("card-trailer")).toHaveAttribute("data-state", "paused");
    expect(screen.getByRole("button", { name: "Play trailer for Movie 11" })).toHaveTextContent(
      "Play trailer",
    );
  });

  it("renders nothing without a trailer", () => {
    const { container } = render(<CardTrailer card={card(2)} />);
    expect(container).toBeEmptyDOMElement();
  });
});

function Preview({ onTime, loop = false }: { onTime: (s: number) => void; loop?: boolean }) {
  const host = useRef<HTMLDivElement>(null);
  const yt = useYouTube({
    host,
    videoId: "abc",
    start: 10,
    window: 30,
    run: true,
    muted: false,
    loop,
    onTime,
  });
  return (
    <div>
      <div ref={host} />
      <span data-testid="state">{yt.state}</span>
      <span data-testid="muted">{String(yt.muted)}</span>
      <button type="button" onClick={() => yt.setSound(true)}>
        sound on
      </button>
      <button type="button" onClick={() => yt.setSound(false)}>
        sound off
      </button>
      <button type="button" onClick={yt.restart}>
        replay
      </button>
    </div>
  );
}

describe("useYouTube preview mode", () => {
  it("plays a 30-second window with sound, reports time, stops at the end and replays", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const onTime = vi.fn();
    render(<Preview onTime={onTime} />);
    await waitFor(() => expect(players).toHaveLength(1));
    const p = players[0];
    expect(p?.opts.playerVars).toMatchObject({ start: 10, end: 40 });
    fire(p, "onReady");
    expect(p?.unMute).toHaveBeenCalled();
    expect(screen.getByTestId("muted")).toHaveTextContent("false");
    fire(p, "onStateChange", 1);
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(onTime).toHaveBeenCalledWith(2);
    fire(p, "onStateChange", 0);
    expect(screen.getByTestId("state")).toHaveTextContent("paused");
    fireEvent.click(screen.getByText("replay"));
    expect(p?.seekTo).toHaveBeenCalledWith(10, true);
    fireEvent.click(screen.getByText("sound off"));
    expect(p?.mute).toHaveBeenCalledTimes(2);
    expect(screen.getByTestId("muted")).toHaveTextContent("true");
    fireEvent.click(screen.getByText("sound on"));
    expect(p?.unMute).toHaveBeenCalledTimes(2);
    act(() => {
      Object.defineProperty(document, "visibilityState", { value: "hidden", configurable: true });
      document.dispatchEvent(new Event("visibilitychange"));
    });
    expect(p?.pauseVideo).toHaveBeenCalled();
    Object.defineProperty(document, "visibilityState", { value: "visible", configurable: true });
  });

  it("stops the preview at the end of the window even when YouTube keeps playing", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const onTime = vi.fn();
    render(<Preview onTime={onTime} />);
    await waitFor(() => expect(players).toHaveLength(1));
    const p = players[0] as Fake;
    let now = 10;
    p.getCurrentTime = () => now;
    fire(p, "onReady");
    fire(p, "onStateChange", 1);
    now = 41;
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(p.pauseVideo).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("state")).toHaveTextContent("paused");
    expect(onTime).toHaveBeenLastCalledWith(30);
    act(() => {
      vi.advanceTimersByTime(600);
    });
    expect(p.pauseVideo).toHaveBeenCalledTimes(1);
  });

  it("loops a card trailer back to its start at the end of the window", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    render(<Preview onTime={vi.fn()} loop />);
    await waitFor(() => expect(players).toHaveLength(1));
    const p = players[0] as Fake;
    p.getCurrentTime = () => 45;
    fire(p, "onReady");
    act(() => {
      vi.advanceTimersByTime(300);
    });
    expect(p.seekTo).toHaveBeenCalledWith(10, true);
    expect(p.pauseVideo).not.toHaveBeenCalled();
  });
});

describe("Details trailer full screen", () => {
  async function playing() {
    useSession.setState({ ...freshSession(), moods: ["hyped"] });
    renderAt(null, "/movie/1-movie-1-2001", [at("/movie/:idSlug", <Details />)]);
    await waitFor(() => expect(players).toHaveLength(1));
    const p = players[0] as Fake;
    fire(p, "onReady");
    fire(p, "onStateChange", 1);
    return p;
  }

  it("covers the page when the browser has no full screen (iPhone), with play/pause, sound and close only", async () => {
    const p = await playing();
    fireEvent.click(screen.getByRole("button", { name: "Full screen" }));
    const dialog = screen.getByRole("dialog", { name: "Movie 1 trailer, full screen" });
    expect(dialog).toHaveClass("fs", "fs-fake");
    expect(document.documentElement.style.overflow).toBe("hidden");
    expect(screen.queryByRole("heading", { level: 1 })).toBeNull();
    expect(
      within(dialog)
        .getAllByRole("button")
        .map((b) => b.getAttribute("aria-label")),
    ).toEqual(["Exit full screen", "Pause", "Turn sound on"]);
    fireEvent.click(screen.getByRole("button", { name: "Pause" }));
    expect(p.pauseVideo).toHaveBeenCalled();
    fire(p, "onStateChange", 2);
    // paused: our own layer covers YouTube's "More videos"
    const plays = screen.getAllByRole("button", { name: "Play" });
    expect(plays[0]).toHaveClass("fsbig");
    fireEvent.click(plays[0] as HTMLElement);
    expect(p.playVideo).toHaveBeenCalledTimes(2);
    fireEvent.click(screen.getByRole("button", { name: "Turn sound on" }));
    expect(p.unMute).toHaveBeenCalled();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(document.documentElement.style.overflow).toBe("");
    expect(screen.getByRole("heading", { level: 1 })).toHaveTextContent("Movie 1");
  });

  it("uses the browser's full screen where there is one, and turns phones sideways", async () => {
    const lock = vi.fn(async () => undefined);
    const request = vi.fn(async function (this: HTMLElement) {
      Object.defineProperty(document, "fullscreenElement", { value: this, configurable: true });
    });
    const exit = vi.fn(async () => {
      Object.defineProperty(document, "fullscreenElement", { value: null, configurable: true });
      document.dispatchEvent(new Event("fullscreenchange"));
    });
    Object.defineProperty(document, "fullscreenEnabled", { value: true, configurable: true });
    Object.defineProperty(document, "exitFullscreen", { value: exit, configurable: true });
    Object.defineProperty(HTMLElement.prototype, "requestFullscreen", { value: request, configurable: true });
    Object.defineProperty(window.screen, "orientation", {
      value: { lock, unlock: vi.fn() },
      configurable: true,
    });
    await playing();
    fireEvent.click(screen.getByRole("button", { name: "Full screen" }));
    await waitFor(() => expect(screen.getByRole("dialog")).toHaveClass("fs"));
    expect(screen.getByRole("dialog")).not.toHaveClass("fs-fake");
    expect(request).toHaveBeenCalled();
    expect(lock).toHaveBeenCalledWith("landscape");
    fireEvent.click(screen.getByRole("button", { name: "Exit full screen" }));
    expect(exit).toHaveBeenCalled();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    for (const name of ["fullscreenEnabled", "exitFullscreen", "fullscreenElement"])
      Reflect.deleteProperty(document, name);
    Reflect.deleteProperty(HTMLElement.prototype, "requestFullscreen");
    Reflect.deleteProperty(window.screen, "orientation");
  });
});
