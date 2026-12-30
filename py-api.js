// Online version of the demo (GitHub Pages): there is no server, so the calls to /api/...
// are answered by the same Python code running in this browser (see py-worker.js).
(() => {
  const realFetch = window.fetch.bind(window);
  const worker = new Worker(new URL("py-worker.js", document.baseURI), { type: "module" });
  const pending = new Map();
  let nextId = 1, dead = null;

  const banner = document.createElement("div");
  banner.setAttribute("role", "status");
  banner.style.cssText = "position:fixed;left:50%;bottom:20px;transform:translateX(-50%);z-index:9999;max-width:90vw;"
    + "padding:12px 20px;border-radius:12px;background:#10263a;color:#fff;font:14px/1.4 system-ui,sans-serif;box-shadow:0 6px 24px #0006";
  banner.textContent = "Loading the model in your browser. The first visit can take up to a minute…";
  document.addEventListener("DOMContentLoaded", () => { if (!ready) document.body.append(banner); });
  let ready = false;

  const fail = (message) => {
    dead = message;
    banner.textContent = `The demo could not load: ${message}. Check your connection and reload the page.`;
    if (document.body) document.body.append(banner);
    for (const p of pending.values()) p.fail(new Error(message));
    pending.clear();
  };
  worker.onerror = (e) => fail(e.message || "the Python engine did not start");
  worker.onmessage = ({ data: m }) => {
    if (m.type === "ready") { ready = true; banner.remove(); return; }
    if (m.type === "fatal") return fail(m.message);
    const p = pending.get(m.id);
    if (p) p[m.type](m);
  };

  function call(path, options = {}) {
    if (dead) return Promise.reject(new Error(dead));
    return new Promise((resolve, reject) => {
      const id = nextId++, enc = new TextEncoder();
      let stream = null;
      pending.set(id, {
        json: (m) => { pending.delete(id); resolve(new Response(m.body, { status: m.status, headers: { "Content-Type": "application/json" } })); },
        open: () => resolve(new Response(new ReadableStream({ start(c) { stream = c; } }), { status: 200, headers: { "Content-Type": "application/x-ndjson" } })),
        line: (m) => stream.enqueue(enc.encode(m.body + "\n")),
        end: () => { pending.delete(id); stream.close(); },
        fail: (e) => (stream ? stream.error(e) : reject(e)),
      });
      worker.postMessage({ id, path, body: options.body || "{}" });
    });
  }
  window.fetch = (url, options) =>
    typeof url === "string" && url.startsWith("/api/") ? call(url.split("?")[0], options) : realFetch(url, options);
})();
