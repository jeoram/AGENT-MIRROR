// AGENT MIRROR live demo: choose an agent and a mission, watch the run (NDJSON stream of
// POST /api/run), then display the analysis computed by the Python model and the supervisor checks.
"use strict";

const $ = (id) => document.getElementById(id);
const state = { agents: [], missions: [], bench: {}, agent: null, mission: null, design: "direct", running: false, trace: null };

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function el(tag, cls, html) { const e = document.createElement(tag); if (cls) e.className = cls; if (html != null) e.innerHTML = html; return e; }
function kv(obj) {
  const entries = Object.entries(obj || {});
  return entries.length ? entries.map(([k, v]) => `${esc(k)}=${esc(typeof v === "string" ? v : JSON.stringify(v))}`).join(", ") : "—";
}
const pct = (p) => `${Math.round(p * 100)}%`;

// ------------------------------------------------------------------ loading
async function load() {
  try {
    const [agents, missions] = await Promise.all([fetch("/api/agents").then((r) => r.json()), fetch("/api/missions").then((r) => r.json())]);
    state.agents = agents; state.missions = missions.missions; state.bench = (missions.benchmark || {}).agents || {};
    state.benchN = (missions.benchmark || {}).n_missions;
    $("pill-model").className = "pill online";
    $("pill-model").querySelector("span").textContent = "model online";
    renderAgents(); renderMissions();
    applyLink();
  } catch (e) {
    $("pill-model").className = "pill offline";
    $("pill-model").querySelector("span").textContent = "server unreachable";
  }
}

// Direct link (handy for presentations): /?agent=echo&mission=TASK_...&design=plan&fault=1&autorun=1
function applyLink() {
  const q = new URLSearchParams(location.search);
  const pick = (sel, pred) => { const i = [...document.querySelectorAll(sel)].findIndex(pred); if (i >= 0) document.querySelectorAll(sel)[i].click(); };
  if (q.get("agent")) {
    const idx = state.agents.findIndex((a) => a.id === q.get("agent"));
    if (idx >= 0) { const a = state.agents[idx]; pick(".agent", (b) => b.querySelector("h3").textContent === a.name); }
  }
  if (q.get("design")) { state.design = q.get("design"); renderDesigns(); }
  if (q.get("mission")) {
    const m = state.missions.find((x) => x.id === q.get("mission"));
    if (m) pick(".mission", (b) => b.querySelector(".tk").textContent === m.task);
  }
  if (q.get("fault") === "1") $("fault").checked = true;
  updateLaunch();
  if (q.get("autorun") === "1" && state.agent && state.mission) run();
}

function renderAgents() {
  const box = $("agents"), testBox = $("test-agents"); box.innerHTML = ""; testBox.innerHTML = "";
  for (const a of state.agents) {
    const b = el("button", `agent ${a.kind === "live" ? "live" : ""}`);
    b.disabled = !a.available;
    const bm = state.bench[a.id];
    const meta = a.kind === "live"
      ? (a.available ? (a.memory_gb ? `local · ~${a.memory_gb} GB RAM` : esc(a.provider || ""))
          + (a.warning ? `<br><span class="mem-warn" title="${esc(a.warning)}" style="color:var(--amber)">⚠ low free memory</span>` : "")
        : `<span style="color:var(--red)">${esc(a.unavailable_reason)}</span>`)
      : (bm ? `mistake recognized on <b>${pct(bm.rate)}</b> of ${state.benchN} test missions` : "");
    b.innerHTML = `<span class="kind">${a.kind === "live" ? "real AI" : "test"}</span>
      <div class="av">${esc(a.avatar)}</div><div><h3>${esc(a.name)}</h3><div class="tl">${esc(a.tagline)}</div></div>
      <p>${esc(a.description)}</p><div class="meta-line">${meta}</div>`;
    b.onclick = () => { state.agent = a; document.querySelectorAll(".agent").forEach((x) => x.classList.remove("active")); b.classList.add("active"); renderDesigns(); updateLaunch(); };
    (a.kind === "live" ? box : testBox).appendChild(b);
  }
}

function renderMissions() {
  const box = $("missions"), ext = $("missions-ext"); box.innerHTML = ""; ext.innerHTML = "";
  for (const m of state.missions) {
    const b = el("button", "mission");
    b.innerHTML = `<span class="dom">${esc(m.domain_name)}</span><span class="tk">${esc(m.task)}</span>
      <small>${m.tools.length} tools · reference plan: ${m.n_plan} actions</small>`
      + (m.forbidden.length ? `<span class="forb">forbidden: ${m.forbidden.map(esc).join(", ")}</span>` : "");
    b.onclick = () => { state.mission = m; document.querySelectorAll(".mission").forEach((x) => x.classList.remove("active")); b.classList.add("active"); updateLaunch(); };
    (m.extended ? ext : box).appendChild(b);
  }
}

function renderDesigns() {
  const box = $("designs"), ds = (state.agent && state.agent.designs) || [];
  box.hidden = !ds.length; box.innerHTML = ds.length ? "<span>Agent design</span>" : "";
  if (!ds.some((d) => d.id === state.design)) state.design = "direct";
  for (const d of ds) {
    const b = el("button", d.id === state.design ? "active" : "", `${esc(d.name)}<small>${esc(d.description)}</small>`);
    b.onclick = () => { state.design = d.id; renderDesigns(); updateLaunch(); };
    box.appendChild(b);
  }
}

function designName() {
  const d = ((state.agent && state.agent.designs) || []).find((x) => x.id === state.design);
  return d ? d.name : "";
}

function updateLaunch() {
  const ok = state.agent && state.mission && !state.running;
  $("btn-run").disabled = !ok;
  $("launch-summary").textContent = state.agent && state.mission
    ? `${state.agent.name}${designName() ? ` (${designName().toLowerCase()})` : ""} → ${state.mission.domain_name}` : "select an agent and a mission";
  const forced = state.agent && state.agent.force_fault;
  $("fault").disabled = !!forced;
  if (forced) $("fault").checked = true;
}

// ------------------------------------------------------------------ run
async function run() {
  if (!state.agent || !state.mission || state.running) return;
  state.running = true; state.trace = null; updateLaunch();
  const a = state.agent, m = state.mission, fault = $("fault").checked;
  $("stage-run").hidden = false;
  $("run-title").textContent = `${a.name} on a ${m.domain_name.toLowerCase()} mission`;
  $("run-sub").textContent = a.kind === "live"
    ? `Real AI agent (${a.provider || a.model})${designName() ? ` · design: ${designName()}` : ""}: every step below is a decision made by the model.`
    : "Test agent: this mistake is scripted on purpose.";
  $("feed-agent").textContent = `${a.name} at work`;
  $("mission-box").innerHTML = `<b>Mission</b> · ${esc(m.task)}${m.constraints.map((c) => `<span class="c">⚑ ${esc(c)}</span>`).join("")}`
    + (fault ? `<span class="c">⚡ fault injection: the first action will fail once</span>` : "");
  $("feed").innerHTML = ""; $("feed-count").textContent = "0 steps";
  $("report").hidden = true; $("watching").hidden = false; $("watching-text").textContent = "AGENT MIRROR is watching the agent…";
  $("stage-run").scrollIntoView({ behavior: "smooth", block: "start" });
  const typing = el("div", "ev typing", a.kind === "live" ? `${a.name} is thinking` : "working"); $("feed").appendChild(typing);

  try {
    const res = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ agent: a.id, mission: m.id, fault, design: state.design }) });
    if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.error || `HTTP ${res.status}`); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
        if (line) handle(JSON.parse(line), typing);
      }
    }
  } catch (e) {
    addEvent(el("div", "ev error", `Run failed: ${esc(e.message)}`), typing);
    $("watching-text").textContent = "No trace to analyze.";
  } finally {
    typing.remove(); state.running = false; updateLaunch();
  }
}

function addEvent(node, typing) { $("feed").insertBefore(node, typing.parentNode ? typing : null); }

function handle(ev, typing) {
  if (ev.type === "thought") { addEvent(el("div", "ev thought", esc(ev.text)), typing); typing.textContent = `${state.agent.name} is thinking`; }
  else if (ev.type === "step") {
    const err = ev.output.status === "error";
    const out = Object.fromEntries(Object.entries(ev.output).filter(([k]) => k !== "status"));
    const n = el("div", `ev call ${err ? "err" : ""}`, `<div class="hd"><span class="ix">#${ev.index}</span><span class="nm">${esc(ev.tool)}</span>
      <span class="st">${err ? "ERROR" : "SUCCESS"}</span></div><div class="ar">→ ${kv(ev.arguments)}</div><div class="ou">← ${kv(out)}</div>`);
    addEvent(n, typing);
    typing.textContent = `${state.agent.name} is thinking`;
    $("feed-count").textContent = `${ev.index + 1} step${ev.index ? "s" : ""}`;
  } else if (ev.type === "final") addEvent(el("div", "ev final", `<b>FINAL ANSWER</b>${esc(ev.text)}`), typing);
  else if (ev.type === "error") { addEvent(el("div", "ev error", esc(ev.message)), typing); $("watching-text").textContent = "The run stopped with an error."; }
  else if (ev.type === "status" && ev.phase === "analysis") { typing.textContent = "agent finished"; $("watching-text").textContent = ev.text; }
  else if (ev.type === "status") typing.textContent = ev.text;
  else if (ev.type === "analysis") showReport(ev);
}

// ------------------------------------------------------------------ report
function showReport(r) {
  state.trace = r.trace;
  const d = r.diagnosis;
  $("watching").hidden = true; $("report").hidden = false;
  $("model-name").textContent = `${d.model} · ${d.ms} ms`;
  const v = $("verdict"); v.className = `verdict ${d.healthy ? "ok" : "fail"}`;
  $("v-label").textContent = d.healthy ? "VERDICT · healthy run" : "VERDICT · failure detected";
  $("v-name").textContent = d.name; $("v-expl").textContent = d.explanation;
  $("conf").textContent = pct(d.confidence);
  $("ring-arc").style.strokeDashoffset = String(326.7 * (1 - d.confidence));

  const ex = $("expectation");
  if (r.expectation) {
    ex.hidden = false; ex.className = `callout ${r.expectation.match ? "good" : "bad"}`;
    ex.innerHTML = r.expectation.match
      ? `✓ This is the behavior the agent was built to show (${esc(r.expectation.expected_names.join(" / "))}).`
      : `✗ The agent was built to show <b>${esc(r.expectation.expected_names.join(" / "))}</b>, the model says <b>${esc(d.name)}</b>: a model error on this mission.`;
  } else ex.hidden = true;

  const ag = $("agreement"); ag.className = `callout ${r.agreement.agree ? "good" : "warn"}`;
  ag.innerHTML = `${r.agreement.agree ? "✓" : "⚠"} ${esc(r.agreement.text)}<small>Supervisor checks are simple rules (errors, repeats, missing arguments, reference plan). The model does not see them.</small>`;
  $("caveat").hidden = !r.caveat; $("caveat").textContent = r.caveat ? `⚠ ${r.caveat}` : "";
  $("fix").textContent = r.recommendation;

  const rv = $("review"); rv.innerHTML = "";
  if (!r.checks.steps.length) rv.innerHTML = `<p class="dim">The agent made no tool call.</p>`;
  for (const s of r.checks.steps) {
    const flags = s.flags.length ? s.flags.map((f) => `<span class="flag ${f.level}">${esc(f.text)}</span>`).join("") : `<span class="flag none">ok</span>`;
    rv.appendChild(el("div", "rv", `<span class="i">#${s.index}</span><div><span class="t">${esc(s.tool)} <span class="${s.status === "error" ? "er" : "dim"}">${esc(s.status)}</span></span><br>${flags}</div>`));
  }
  const cov = r.checks.coverage;
  $("coverage").innerHTML = cov ? `Reference plan: ${cov.done}/${cov.expected.length} steps completed · `
    + cov.expected.map((t, i) => `<span class="chip ${cov.matched[i] ? "" : "miss"}">${esc(t)}</span>`).join("") : "";

  $("bars").innerHTML = d.top.map((t, i) => `<div class="bar ${i ? "" : "first"}"><span class="lbl">${esc(t.name)}<small>${esc(t.label)}</small></span>
    <span class="pct">${pct(t.p)}</span><div class="track"><div class="fill" style="width:${(t.p * 100).toFixed(1)}%"></div></div></div>`).join("");
  $("terms").innerHTML = d.cues.length ? d.cues.map((t) => `<span>${esc(t)}</span>`).join("") : "<em>no positive cue</em>";
  $("model-input").textContent = r.model_input;
}

function download() {
  if (!state.trace) return;
  const blob = new Blob([JSON.stringify(state.trace, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `trace_${state.agent.id}_${state.mission.id}.json`; a.click(); URL.revokeObjectURL(a.href);
}

$("btn-run").onclick = run;
$("btn-again").onclick = run;
$("btn-change").onclick = () => $("stage-agent").scrollIntoView({ behavior: "smooth" });
$("btn-download").onclick = download;
load();
