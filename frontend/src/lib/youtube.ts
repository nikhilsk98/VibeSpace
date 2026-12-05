/**
 * YouTube trailers without YouTube's cookies. The player is the privacy-enhanced embed (youtube-nocookie.com),
 * driven over the embed's postMessage widget protocol (`enablejsapi=1`), the same messages the IFrame Player API
 * script sends. That script is not loaded: it comes from www.youtube.com and sets third-party cookies. Players start
 * muted unless sound is allowed and play inline on phones. When the embed never answers (blocked or offline),
 * `onError` fires so the card keeps its poster.
 */
export interface YTPlayer {
  playVideo(): void;
  pauseVideo(): void;
  stopVideo(): void;
  mute(): void;
  unMute(): void;
  isMuted(): boolean;
  seekTo(seconds: number, allowSeekAhead: boolean): void;
  getCurrentTime(): number;
  destroy(): void;
}

export interface YTPlayerEvent {
  target: YTPlayer;
  data: number;
}

export interface YTPlayerOptions {
  host?: string;
  videoId: string;
  width?: string | number;
  height?: string | number;
  playerVars?: Record<string, string | number>;
  events?: {
    onReady?: (e: YTPlayerEvent) => void;
    onStateChange?: (e: YTPlayerEvent) => void;
    onError?: (e: YTPlayerEvent) => void;
  };
}

export interface YTNamespace {
  Player: new (el: HTMLElement, options: YTPlayerOptions) => YTPlayer;
  PlayerState: { ENDED: number; PLAYING: number; PAUSED: number; BUFFERING: number; CUED: number };
}

declare global {
  interface Window {
    /** Set by tests (a fake player); the app otherwise uses the embed player below. */
    YT?: YTNamespace;
  }
}

export const PLAYING = 1;
export const ENDED = 0;
export const NOCOOKIE = "https://www.youtube-nocookie.com";
/** How long the embed may take to answer before the trailer counts as unavailable. */
export const HANDSHAKE_MS = 6000;
const LISTEN_EVERY_MS = 250;
let nextId = 0;

interface WidgetMessage {
  event?: unknown;
  info?: unknown;
}

/** A player for one youtube-nocookie embed, controlled with postMessage. */
export class EmbedPlayer implements YTPlayer {
  private readonly frame: HTMLIFrameElement;
  private readonly host: string;
  private readonly id = ++nextId;
  private readonly events: NonNullable<YTPlayerOptions["events"]>;
  private ready = false;
  private gone = false;
  private time: number;
  private muted = true;
  private state = -1;
  private queue: string[] = [];
  private listen = 0;
  private handshake = 0;

  constructor(el: HTMLElement, options: YTPlayerOptions) {
    this.host = options.host ?? NOCOOKIE;
    this.events = options.events ?? {};
    const vars = options.playerVars ?? {};
    this.time = Number(vars.start ?? 0);
    const params = new URLSearchParams({ enablejsapi: "1", widgetid: String(this.id) });
    for (const [k, v] of Object.entries(vars)) params.set(k, String(v));
    if (!params.has("origin")) params.set("origin", window.location.origin);
    this.frame = document.createElement("iframe");
    this.frame.src = `${this.host}/embed/${encodeURIComponent(options.videoId)}?${params.toString()}`;
    this.frame.title = "YouTube video player";
    this.frame.width = String(options.width ?? "100%");
    this.frame.height = String(options.height ?? "100%");
    this.frame.allow = "autoplay; encrypted-media; picture-in-picture";
    this.frame.referrerPolicy = "strict-origin-when-cross-origin";
    // decorative (no YouTube controls): the app's own buttons control it, so it never takes the keyboard focus
    this.frame.tabIndex = -1;
    window.addEventListener("message", this.onMessage);
    this.frame.addEventListener("load", this.startListening);
    el.replaceWith(this.frame);
    this.handshake = window.setTimeout(() => {
      if (!this.ready && !this.gone) this.emit("onError", 0);
    }, HANDSHAKE_MS);
  }

  /** Ask the embed to send its events here; repeated until it answers (the first post can arrive too early). */
  private readonly startListening = () => {
    window.clearInterval(this.listen);
    const hello = JSON.stringify({ event: "listening", id: this.id, channel: "widget" });
    this.post(hello);
    this.listen = window.setInterval(() => this.post(hello), LISTEN_EVERY_MS);
  };

  private readonly onMessage = (e: MessageEvent) => {
    if (this.gone || e.origin !== this.host || e.source !== this.frame.contentWindow) return;
    let data: WidgetMessage;
    try {
      data = (typeof e.data === "string" ? JSON.parse(e.data) : e.data) as WidgetMessage;
    } catch {
      return;
    }
    if (!data || typeof data.event !== "string") return;
    window.clearInterval(this.listen);
    const info = data.info;
    switch (data.event) {
      case "onReady":
        if (this.ready) return;
        this.ready = true;
        window.clearTimeout(this.handshake);
        // the embed sends these events only to pages that subscribe (as the IFrame API script does)
        for (const name of ["onStateChange", "onError"]) this.post(this.message("addEventListener", [name]));
        for (const msg of this.queue.splice(0)) this.post(msg);
        this.emit("onReady", 0);
        break;
      case "initialDelivery":
      case "infoDelivery":
        if (info && typeof info === "object") {
          const i = info as { currentTime?: unknown; muted?: unknown; playerState?: unknown };
          if (typeof i.currentTime === "number") this.time = i.currentTime;
          if (typeof i.muted === "boolean") this.muted = i.muted;
          if (typeof i.playerState === "number" && this.ready) this.changeState(i.playerState);
        }
        break;
      case "onStateChange":
        if (typeof info === "number") this.changeState(info);
        break;
      case "onError":
        window.clearTimeout(this.handshake);
        this.emit("onError", typeof info === "number" ? info : 0);
        break;
    }
  };

  private changeState(state: number): void {
    if (state === this.state) return;
    this.state = state;
    // no captions over the card: YouTube turns them on for muted autoplay once the video plays
    if (state === PLAYING) this.post(this.message("unloadModule", ["captions"]));
    this.emit("onStateChange", state);
  }

  private emit(name: "onReady" | "onStateChange" | "onError", data: number): void {
    this.events[name]?.({ target: this, data });
  }

  private post(message: string): void {
    this.frame.contentWindow?.postMessage(message, this.host);
  }

  private message(func: string, args: unknown[] = []): string {
    return JSON.stringify({ event: "command", func, args, id: this.id, channel: "widget" });
  }

  private command(func: string, args: unknown[] = []): void {
    if (this.gone) return;
    const msg = this.message(func, args);
    if (this.ready) this.post(msg);
    else this.queue.push(msg);
  }

  playVideo(): void {
    this.command("playVideo");
  }
  pauseVideo(): void {
    this.command("pauseVideo");
  }
  stopVideo(): void {
    this.command("stopVideo");
  }
  mute(): void {
    this.muted = true;
    this.command("mute");
  }
  unMute(): void {
    this.muted = false;
    this.command("unMute");
  }
  isMuted(): boolean {
    return this.muted;
  }
  seekTo(seconds: number, allowSeekAhead: boolean): void {
    this.time = seconds;
    this.command("seekTo", [seconds, allowSeekAhead]);
  }
  getCurrentTime(): number {
    return this.time;
  }
  destroy(): void {
    this.gone = true;
    window.clearInterval(this.listen);
    window.clearTimeout(this.handshake);
    window.removeEventListener("message", this.onMessage);
    this.frame.removeEventListener("load", this.startListening);
    this.frame.remove();
  }
}

const EMBED: YTNamespace = {
  Player: EmbedPlayer,
  PlayerState: { ENDED: 0, PLAYING: 1, PAUSED: 2, BUFFERING: 3, CUED: 5 },
};

/** The player namespace: a test's fake when one is installed, else the cookieless embed player. */
export function loadYouTube(): Promise<YTNamespace> {
  return Promise.resolve(window.YT?.Player ? window.YT : EMBED);
}

export function youtubeWatchUrl(key: string, start = 0): string {
  return `https://www.youtube.com/watch?v=${encodeURIComponent(key)}${start ? `&t=${start}s` : ""}`;
}
