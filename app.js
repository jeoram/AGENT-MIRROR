// AGENT MIRROR: web interface.
// The browser keeps the trace in memory; on every edit it sends it to the API
// (POST /api/diagnose) and displays the diagnosis returned by the Python model.

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

const state = {
  examples: [],   // examples returned by GET /api/examples
  ex: null,       // selected example
  steps: [],      // steps being edited: {tool, arguments, status, output}
  timer: null,    // debounce: wait 300 ms after the last keystroke
  seq: 0,         // request number, to ignore responses that arrive late
  typing: null,   // running "typewriter" animation
};

// ------------------------------------------------------------------ HTTP calls
async function api(method, path, body) {
  const t0 = performance.now();
  const res = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json().catch(() => ({}));
  logRequest(method, path, res.status, performance.now() - t0, data);
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function logRequest(method, path, status, ms, data) {
  const li = document.createElement("li");
  const extra = data && data.prediction ? `→ ${data.prediction}` : Array.isArray(data) ? `${data.length} items` : "";
  li.innerHTML = `${new Date().toLocaleTimeString()} <span class="m">${method}</span> ${esc(path)} ` +
    `<span class="${status < 400 ? "ok" : "ko"}">${status}</span> ${ms.toFixed(0)} ms <span class="x">${esc(extra)}</span>`;
  const log = $("#log");
  log.prepend(li);
  while (log.children.length > 40) log.lastChild.remove();
}

// ------------------------------------------------------------------ startup
async function init() {
  // number the pipeline nodes for the cascading animation
  [...$("#pipeline").children].forEach((el, k) => el.style.setProperty("--k", k));
  try {
    const [info, examples] = await Promise.all([api("GET", "/api/info"), api("GET", "/api/examples")]);
    renderInfo(info);
    state.examples = examples;
    renderExampleList();
    select(examples[0].slug);
  } catch (e) {
    const pill = $("#pill-model");
    pill.className = "pill offline";
    pill.lastElementChild.textContent = "server unreachable";
  }
}

function renderInfo(info) {
  const pill = $("#pill-model");
  pill.className = "pill online";
  pill.lastElementChild.textContent = "model online";
  $("#pill-features").textContent = `${info.n_features.toLocaleString("en-US")} features · ${info.n_classes} classes`;
  const s = info.scores || {};
  if (s.test != null) $("#pill-score").textContent = `macro-F1 test ${s.test.toFixed(2)} · hard ${(s.hard_evaluation ?? 0).toFixed(2)}`;
  $("#model-name").textContent = info.model;
}

// ------------------------------------------------------------------ scenarios
function renderExampleList() {
  $("#examples").innerHTML = state.examples.map((ex) => {
    const [num, ...rest] = ex.title.split(". ");
    return `<li data-slug="${ex.slug}"><span class="n">${esc(num.padStart(2, "0"))}</span>
      <div>${esc(rest.join(". ") || ex.title)}<small>${ex.truth ? "expected: " + esc(ex.truth_name) : ""}</small></div></li>`;
  }).join("");
}

function select(slug) {
  state.ex = state.examples.find((e) => e.slug === slug);
  state.steps = structuredClone(state.ex.steps);
  document.querySelectorAll("#examples li").forEach((li) => li.classList.toggle("active", li.dataset.slug === slug));
  $("#task").textContent = state.ex.task;
  $("#story").textContent = state.ex.story;
  $("#meta").innerHTML =
    state.ex.constraints.map((c) => `<span class="c">⚑ ${esc(c)}</span>`).join("") +
    state.ex.tools.map((t) => `<span>⚙ ${esc(t)}</span>`).join("");
  renderSteps();
  diagnose();
}

// ------------------------------------------------------------------ step editor
function renderSteps() {
  $("#steps").innerHTML = state.steps.map((s, i) => `
    <div class="step ${s.status === "error" ? "is-error" : ""}" data-i="${i}">
      <div class="rail"><span class="idx">${String(i).padStart(2, "0")}</span></div>
      <div class="body">
        <div class="row1">
          <span class="kw">CALL</span>
          <input class="tool" data-f="tool" value="${esc(s.tool)}" spellcheck="false" placeholder="tool_name">
          <button class="status-btn ${s.status === "error" ? "error" : ""}" data-act="status"
                  title="Toggle success / error">${s.status === "error" ? "✕ ERROR" : "✓ SUCCESS"}</button>
          <div class="acts">
            <button data-act="up" title="Move up">↑</button>
            <button data-act="down" title="Move down">↓</button>
            <button data-act="dup" title="Copy this step to the end">⧉</button>
            <button data-act="del" title="Delete">✕</button>
          </div>
        </div>
        <div class="field"><label>args</label><textarea data-f="arguments" rows="1" spellcheck="false">${esc(s.arguments)}</textarea></div>
        <div class="field"><label>output</label><textarea data-f="output" rows="1" spellcheck="false">${esc(s.output)}</textarea></div>
      </div>
    </div>`).join("");
  document.querySelectorAll("#steps textarea").forEach(autosize);
  const n = state.steps.length;
  $("#step-count").textContent = `${n} step${n > 1 ? "s" : ""}`;
}

function autosize(t) { t.style.height = "auto"; t.style.height = t.scrollHeight + "px"; }

// Typing in a field: update the state without redrawing everything (the cursor stays in place)
$("#steps").addEventListener("input", (e) => {
  const f = e.target.dataset.f;
  if (!f) return;
  const i = +e.target.closest(".step").dataset.i;
  state.steps[i][f] = e.target.value;
  if (e.target.tagName === "TEXTAREA") autosize(e.target);
  schedule();
});

// Step buttons
$("#steps").addEventListener("click", (e) => {
  const btn = e.target.closest("[data-act]");
  if (!btn) return;
  const i = +btn.closest(".step").dataset.i;
  const s = state.steps;
  switch (btn.dataset.act) {
    case "status": s[i].status = s[i].status === "error" ? "success" : "error"; break;
    case "del": s.splice(i, 1); break;
    case "dup": s.push(structuredClone(s[i])); break;
    case "up": if (i > 0) [s[i - 1], s[i]] = [s[i], s[i - 1]]; break;
    case "down": if (i < s.length - 1) [s[i + 1], s[i]] = [s[i], s[i + 1]]; break;
  }
  renderSteps();
  schedule(0);
});

$("#btn-add").addEventListener("click", () => {
  state.steps.push({ tool: "", arguments: "{}", status: "success", output: "" });
  renderSteps();
  document.querySelector("#steps .step:last-child .tool").focus();
});
$("#btn-reset").addEventListener("click", () => select(state.ex.slug));
$("#examples").addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (li) select(li.dataset.slug);
});

// ------------------------------------------------------------------ diagnosis
function schedule(delay = 300) {
  clearTimeout(state.timer);
  $("#verdict").classList.add("scanning");
  state.timer = setTimeout(diagnose, delay);
}

async function diagnose() {
  const seq = ++state.seq;
  $("#verdict").classList.add("scanning");
  runPipeline();
  try {
    const r = await api("POST", "/api/diagnose", { slug: state.ex.slug, steps: state.steps });
    if (seq === state.seq) renderResult(r);
  } catch (e) {
    if (seq === state.seq) renderError(e.message);
  } finally {
    if (seq === state.seq) $("#verdict").classList.remove("scanning");
  }
}

function runPipeline() {
  const p = $("#pipeline");
  p.classList.remove("run");
  void p.offsetWidth;            // restart the CSS animation
  p.classList.add("run");
}

function renderResult(r) {
  const v = $("#verdict");
  v.classList.remove("ok", "fail");
  v.classList.add(r.prediction === "no_failure" ? "ok" : "fail");

  $("#v-label").textContent = r.prediction;
  $("#v-name").textContent = (r.prediction === "no_failure" ? "✓ " : "⚠ ") + r.name;
  typewrite($("#v-expl"), r.explanation);
  setRing(r.confidence);

  // comparison with the expected answer
  const t = $("#truth");
  t.hidden = false;
  if (r.modified) {
    t.className = "truth modified";
    t.innerHTML = "✎ Modified trace: live inference on your version.";
  } else if (r.verdict === "correct") {
    t.className = "truth correct";
    t.innerHTML = `✔ Matches the expected answer: <b>${esc(r.truth_name)}</b>`;
  } else if (r.verdict === "wrong") {
    t.className = "truth wrong";
    t.innerHTML = `✘ Model error. Expected answer: <b>${esc(r.truth_name)}</b>`;
  } else if (r.verdict === "invisible") {
    t.className = "truth invisible";
    t.innerHTML = `◌ Expected answer: <b>${esc(r.truth_name)}</b>. This error is not visible in the agent's actions: category removed from training (known limitation).`;
  } else {
    t.hidden = true;
  }
  if (r.note && !t.hidden) t.innerHTML += `<small>${esc(r.note)}</small>`;
  $("#badge-modified").hidden = !r.modified;

  $("#bars").innerHTML = r.top.map((h, k) => `
    <div class="bar ${k === 0 ? "first" : ""}">
      <span class="lbl">${esc(h.name)}<small>${esc(h.label)}</small></span>
      <span class="pct">${(100 * h.p).toFixed(1)}%</span>
      <div class="track"><div class="fill" data-w="${(100 * h.p).toFixed(1)}"></div></div>
    </div>`).join("");
  requestAnimationFrame(() => document.querySelectorAll("#bars .fill").forEach((f) => (f.style.width = f.dataset.w + "%")));

  $("#terms").innerHTML = r.terms.length
    ? r.terms.map((t, k) => `<span style="animation-delay:${k * 40}ms">${esc(t)}</span>`).join("")
    : "<em>no strong positive cue</em>";

  $("#model-input").innerHTML = highlight(r.model_input);
  $("#pill-latency").textContent = `inference ${r.model_ms} ms · ${r.n_steps} steps`;
}

function renderError(msg) {
  const v = $("#verdict");
  v.classList.remove("ok", "fail");
  $("#v-label").textContent = "request rejected (HTTP 400)";
  $("#v-name").textContent = "Invalid trace";
  typewrite($("#v-expl"), msg);
  setRing(0);
  const t = $("#truth");
  t.hidden = false;
  t.className = "truth error";
  t.textContent = "Fix the field shown above: the diagnosis will resume automatically.";
}

function setRing(p) {
  $("#ring-arc").style.strokeDashoffset = 326.7 * (1 - p);
  const el = $("#conf");
  const from = parseFloat(el.textContent) || 0, to = Math.round(100 * p), t0 = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - t0) / 600);
    el.textContent = Math.round(from + (to - from) * k) + "%";
    if (k < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function typewrite(el, text) {
  clearInterval(state.typing);
  el.textContent = "";
  el.classList.add("typing");
  let i = 0;
  state.typing = setInterval(() => {
    el.textContent = text.slice(0, ++i);
    if (i >= text.length) { clearInterval(state.typing); el.classList.remove("typing"); }
  }, 12);
}

// Highlighting of the text seen by the model: [STEP i], CALL, status=error / success
function highlight(text) {
  return esc(text)
    .replace(/\[STEP \d+\]/g, (m) => `<span class="s">${m}</span>`)
    .replace(/\bCALL\b/g, '<span class="c">CALL</span>')
    .replace(/\berror\b/g, '<span class="e">error</span>')
    .replace(/\bsuccess\b/g, '<span class="o">success</span>');
}

init();
