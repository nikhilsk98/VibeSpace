/**
 * A stand-in for the YouTube embed, served through Playwright route interception (screenshots and E2E never depend
 * on YouTube). youtube-nocookie.com/embed/<key> is answered with a small animated page that speaks the embed's
 * postMessage widget protocol like the real player: it answers "listening" with onReady, starts "playing" `readyMs`
 * after playVideo and reports the time with infoDelivery. Keys that start with "broken" answer onError 150 (an
 * unplayable video). `mode: "block"` aborts the embed instead (the app then keeps the poster). `speed` makes the
 * video time run faster (to check the 30-second preview quickly).
 * Every other request to YouTube is refused, so a test also proves the app never loads YouTube scripts or cookies.
 */
const EMBED = `<!doctype html><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#101830;overflow:hidden}
div{position:absolute;inset:0;background:linear-gradient(120deg,#1d2b5a,#3a1d5a,#1d4a5a);background-size:300% 300%;
animation:m 6s ease-in-out infinite}@keyframes m{50%{background-position:100% 50%}}
p{position:absolute;bottom:30%;width:100%;text-align:center;font:600 28px sans-serif;color:rgba(255,255,255,.35)}
</style><div></div><p>trailer</p><script>
(function () {
  var q = new URLSearchParams(location.search);
  var key = decodeURIComponent(location.pathname.split("/").pop());
  var origin = q.get("origin") || "*";
  var t = Number(q.get("start") || 0), muted = q.get("mute") === "1", timer = null, id = null, ready = false;
  function send(m) { m.id = id; m.channel = "widget"; parent.postMessage(JSON.stringify(m), origin); }
  function info() { send({ event: "infoDelivery", info: { currentTime: t, muted: muted } }); }
  window.__stubPlays = 0;
  addEventListener("message", function (e) {
    var m; try { m = JSON.parse(e.data); } catch (_) { return; }
    if (m.event === "listening") {
      id = m.id;
      if (ready) return;
      ready = true;
      if (key.indexOf("broken") === 0) { send({ event: "onError", info: 150 }); return; }
      send({ event: "initialDelivery", info: { currentTime: t, muted: muted } });
      send({ event: "onReady" });
      return;
    }
    if (m.event !== "command") return;
    if (m.func === "playVideo") {
      clearInterval(timer);
      window.__stubPlays++;
      setTimeout(function () {
        send({ event: "onStateChange", info: 1 });
        timer = setInterval(function () { t += 0.25 * __SPEED__; info(); }, 250);
      }, __READY__);
    } else if (m.func === "pauseVideo") { clearInterval(timer); send({ event: "onStateChange", info: 2 }); }
    else if (m.func === "stopVideo") { clearInterval(timer); }
    else if (m.func === "mute") { muted = true; info(); }
    else if (m.func === "unMute") { muted = false; info(); }
    else if (m.func === "seekTo") { t = Number(m.args && m.args[0]) || 0; info(); }
  });
})();
</script>`;

/** Route the YouTube embeds of `context` (a Playwright BrowserContext or Page). */
export async function installYouTubeStub(context, { mode = "play", readyMs = 300, speed = 1 } = {}) {
  await context.route(/https:\/\/www\.youtube(-nocookie)?\.com\/embed\/.*/, (route) =>
    mode === "block"
      ? route.abort("blockedbyclient")
      : route.fulfill({
          contentType: "text/html",
          body: EMBED.replace("__READY__", String(readyMs)).replace("__SPEED__", String(speed)),
        }),
  );
  await context.route(/https:\/\/(www\.youtube\.com|s\.ytimg\.com|i\.ytimg\.com)\/(?!embed\/).*/, (route) =>
    route.abort("blockedbyclient"),
  );
}
