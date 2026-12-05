/**
 * A stand-in for the YouTube IFrame API, served through Playwright route interception (screenshots and E2E never
 * depend on youtube.com). `iframe_api` defines `YT.Player`, which mounts a real <iframe> pointing at
 * youtube-nocookie.com/embed/<key> (answered with a small animated page) and reports PLAYING after `readyMs`.
 * Keys that start with "broken" fire onError (an unplayable video). `mode: "block"` aborts the script instead.
 */
const API = `
(function () {
  var ENDED = 0, PLAYING = 1, PAUSED = 2;
  function Player(el, opts) {
    var self = this, t = 0, muted = true, timer = null;
    var frame = document.createElement("iframe");
    var key = opts.videoId;
    frame.src = (opts.host || "https://www.youtube.com") + "/embed/" + encodeURIComponent(key) + "?stub=1";
    frame.title = "YouTube video player";
    frame.width = "100%"; frame.height = "100%";
    frame.setAttribute("allow", "autoplay; encrypted-media");
    el.replaceWith(frame);
    var ev = opts.events || {};
    function emit(name, data) { if (ev[name]) ev[name]({ target: self, data: data }); }
    this.playVideo = function () {
      if (String(key).indexOf("broken") === 0) return;
      clearInterval(timer);
      timer = setInterval(function () { t += 0.25; }, 250);
      setTimeout(function () { emit("onStateChange", PLAYING); }, __READY__);
    };
    this.pauseVideo = function () { clearInterval(timer); emit("onStateChange", PAUSED); };
    this.stopVideo = function () { clearInterval(timer); };
    this.mute = function () { muted = true; };
    this.unMute = function () { muted = false; };
    this.isMuted = function () { return muted; };
    this.seekTo = function (s) { t = 0; };
    this.getCurrentTime = function () { return (opts.playerVars && opts.playerVars.start || 0) + t; };
    this.destroy = function () { clearInterval(timer); frame.remove(); };
    this.getIframe = function () { return frame; };
    window.__ytPlayers = (window.__ytPlayers || 0) + 1;
    setTimeout(function () {
      if (String(key).indexOf("broken") === 0) { emit("onError", 150); return; }
      emit("onReady");
    }, 30);
  }
  window.YT = { Player: Player, PlayerState: { ENDED: ENDED, PLAYING: PLAYING, PAUSED: PAUSED, BUFFERING: 3, CUED: 5 } };
  setTimeout(function () { if (window.onYouTubeIframeAPIReady) window.onYouTubeIframeAPIReady(); }, 0);
})();
`;

const EMBED = `<!doctype html><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#101830;overflow:hidden}
div{position:absolute;inset:0;background:linear-gradient(120deg,#1d2b5a,#3a1d5a,#1d4a5a);background-size:300% 300%;
animation:m 6s ease-in-out infinite}@keyframes m{50%{background-position:100% 50%}}
p{position:absolute;bottom:30%;width:100%;text-align:center;font:600 28px sans-serif;color:rgba(255,255,255,.35)}
</style><div></div><p>trailer</p>`;

/** Route the YouTube API and embeds of `context` (a Playwright BrowserContext or Page). */
export async function installYouTubeStub(context, { mode = "play", readyMs = 300 } = {}) {
  await context.route("https://www.youtube.com/iframe_api*", (route) =>
    mode === "block"
      ? route.abort("blockedbyclient")
      : route.fulfill({ contentType: "text/javascript", body: API.replace("__READY__", String(readyMs)) }),
  );
  await context.route(/https:\/\/www\.youtube(-nocookie)?\.com\/embed\/.*/, (route) =>
    route.fulfill({ contentType: "text/html", body: EMBED }),
  );
  await context.route(
    /https:\/\/(www\.youtube\.com|s\.ytimg\.com|i\.ytimg\.com)\/(?!iframe_api).*/,
    (route) => route.abort("blockedbyclient"),
  );
}
