// Mirror: the agent clinic. Mirror talks with the user like a doctor with a patient's family:
// it asks which agent to examine and on which task, watches the run (NDJSON stream of POST /api/run),
// then delivers the diagnosis computed by the Python model, the symptoms and the treatment.
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (p) => `${Math.round(p * 100)}%`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const norm = (s) => String(s || "").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").trim();

const S = { agents: [], missions: [], bench: {}, benchN: 0, agent: null, design: "direct", mission: null, fault: false,
  running: false, last: null, options: [], steps: 0, errors: 0, t0: 0, timer: null };

// ================================================================ Mirror's face
function face(mode, text) {
  S.mode = mode || "";
  for (const o of [$("orb"), $("orb-top")]) o.className = `orb ${o.id === "orb-top" ? "sm " : ""}${S.mode}${V.talking ? " voice" : ""}`;
  if (text) $("orb-state").textContent = text;
}

// ================================================================ voice (Web Speech API, built into the browser)
// Mirror reads its messages aloud and narrates the examination; the microphone lets the user answer by voice.
const V = { on: localStorage.getItem("mirror-voice") !== "off", voice: null, talking: false,
  synth: window.speechSynthesis || null, Rec: window.SpeechRecognition || window.webkitSpeechRecognition || null, rec: null, listening: false };

function pickVoice() {
  if (!V.synth) return;
  const vs = V.synth.getVoices().filter((v) => /^en(-|_|$)/i.test(v.lang));
  const rank = (v) => (/natural/i.test(v.name) ? 0 : /google/i.test(v.name) ? 1 : /aria|jenny|guy|zira|david/i.test(v.name) ? 2 : 3) + (/en-us/i.test(v.lang) ? 0 : .5);
  V.voice = vs.sort((a, b) => rank(a) - rank(b))[0] || null;
}
if (V.synth) { pickVoice(); V.synth.onvoiceschanged = pickVoice; }

function spoken(text) {
  return String(text || "").replace(/#(\d+) /g, "At step $1, ").replace(/[_#]/g, " ").replace(/[“”«»]/g, "").replace(/→|←|⚑|✓|✗|⚠/g, "").replace(/\s+/g, " ").trim();
}
function setTalking(on) {
  V.talking = on;
  for (const o of [$("orb"), $("orb-top")]) o.classList.toggle("voice", on);
  $("voice-btn").classList.toggle("talking", on);
}
// important = false: skipped if Mirror is still talking (keeps the live commentary from lagging behind).
function speak(text, important = true) {
  const t = spoken(text);
  if (!V.on || !V.synth || !t) return;
  if (!important && (V.synth.speaking || V.synth.pending)) return;
  const u = new SpeechSynthesisUtterance(t);
  if (V.voice) u.voice = V.voice;
  u.lang = V.voice ? V.voice.lang : "en-US"; u.rate = 1.04; u.pitch = 1;
  u.onstart = () => setTalking(true);
  u.onend = u.onerror = () => { if (!V.synth.speaking && !V.synth.pending) setTalking(false); };
  V.synth.speak(u);
}
function hush() { if (V.synth) V.synth.cancel(); setTalking(false); }

function renderVoiceBtn() {
  const b = $("voice-btn");
  b.hidden = !V.synth;
  b.classList.toggle("off", !V.on);
  b.querySelector("span").textContent = V.on ? "Voice on" : "Voice off";
}
$("voice-btn").onclick = () => {
  V.on = !V.on; localStorage.setItem("mirror-voice", V.on ? "on" : "off"); renderVoiceBtn();
  if (V.on) speak("Voice on. I'll explain out loud what I see."); else hush();
};

// Microphone: what the user says is put in the reply box and sent, like a typed answer.
if (V.Rec) {
  $("mic").hidden = false;
  $("mic").onclick = () => {
    if (V.listening) { V.rec.stop(); return; }
    hush();
    V.rec = new V.Rec();
    V.rec.lang = navigator.language || "en-US"; V.rec.interimResults = true; V.rec.maxAlternatives = 1;
    V.rec.onstart = () => { V.listening = true; $("mic").classList.add("on"); $("q").placeholder = "Listening…"; };
    V.rec.onresult = (e) => {
      const r = e.results[e.results.length - 1];
      $("q").value = r[0].transcript;
      if (r.isFinal) $("ask").requestSubmit();
    };
    V.rec.onerror = (e) => { if (e.error === "not-allowed") say("I can't use the microphone: the browser blocked it. Allow it in the address bar, or type your answer."); };
    V.rec.onend = () => { V.listening = false; $("mic").classList.remove("on"); $("q").placeholder = "Reply to Mirror, or pick an option above…"; };
    V.rec.start();
  };
}
renderVoiceBtn();

// ================================================================ conversation
function bubble(who) {
  const m = document.createElement("div");
  m.className = `msg ${who}`;
  m.innerHTML = who === "mirror" ? `<div class="orb"></div><div class="body"></div>` : `<div class="body"></div>`;
  $("chat").appendChild(m);
  scrollChat();
  return m.querySelector(".body");
}
function scrollChat() { const c = $("chat"); c.scrollTop = c.scrollHeight; }

async function typeInto(node, text) {
  if (document.hidden) { node.textContent = text; return; }
  for (let i = 1; i <= text.length; i += 2) { node.textContent = text.slice(0, i); if (i % 24 === 1) scrollChat(); await sleep(9); }
  node.textContent = text;
}

// Mirror speaks: optional label, typed text, then extra HTML (cards, lists) appended instantly.
async function say(text, { label = "", html = "", mode = "speaking", voice = null } = {}) {
  const prev = $("orb").className.includes("scanning") ? "scanning" : "";
  face(mode, mode === "speaking" ? "speaking" : null);
  const b = bubble("mirror");
  if (voice !== null) speak(voice);
  else if (text) speak(label && !/^(symptoms|medical record)$/i.test(label) ? `${label}. ${text}` : text);
  if (label) b.insertAdjacentHTML("beforeend", `<span class="lbl">${esc(label)}</span>`);
  if (text) { const p = document.createElement("p"); b.appendChild(p); await typeInto(p, text); }
  if (html) b.insertAdjacentHTML("beforeend", html);
  scrollChat();
  face(prev, prev ? "examining" : "listening");
  await sleep(180);
  return b;
}
function userSays(text) { bubble("user").textContent = text; }

// Options the user can click, or type (by name, keyword or number).
function offer(options) {
  S.options = options;
  const box = $("chips"); box.innerHTML = "";
  options.forEach((o, i) => {
    if (o.header) { const h = document.createElement("div"); h.className = "chip-head"; h.textContent = o.header; box.appendChild(h); return; }
    const b = document.createElement("button");
    b.type = "button";
    b.className = `chip ${o.cls || ""}`;
    b.disabled = !!o.disabled;
    b.style.animationDelay = `${i * 35}ms`;
    b.innerHTML = `${esc(o.label)}${o.sub ? `<small class="${o.warn ? "w" : ""}">${esc(o.sub)}</small>` : ""}`;
    if (o.title) b.title = o.title;
    b.onclick = () => choose(o, o.label);
    box.appendChild(b);
  });
  setTimeout(scrollChat, 50);
}
function choose(o, said) { hush(); offer([]); userSays(said); o.pick(); }

function lock(on) { $("q").disabled = on; $("ask").querySelector("button").disabled = on; }

$("ask").onsubmit = (e) => {
  e.preventDefault();
  const raw = $("q").value.trim(); if (!raw || S.running) return;
  $("q").value = "";
  const q = norm(raw);
  const opts = S.options.filter((o) => !o.disabled && !o.header);
  let hit = null;
  if (/^\d+$/.test(q) && opts[+q - 1]) hit = opts[+q - 1];
  hit = hit || opts.find((o) => [o.label, ...(o.keys || [])].some((k) => { k = norm(k); return k && (q === k || (k.length > 2 && q.includes(k)) || (q.length > 2 && k.includes(q))); }));
  if (hit) return choose(hit, raw);
  userSays(raw);
  if (/^(help|aide|\?)/.test(q)) return say("I examine an AI agent the way a doctor examines a patient: you choose the agent and a task, I watch it work, then I tell you what went wrong and how to treat it. Pick one of the options below, or type its name or its number.");
  say(opts.length ? "I didn't quite catch that. You can pick one of the options below, or type its name or its number." : "Give me a moment, I'm still examining the patient.");
};

// ================================================================ consultation flow
async function welcome() {
  await say("Hello, I'm Mirror. I examine AI agents the way a doctor examines a patient.");
  await say("You bring me an agent and a task. I watch it work step by step, look for symptoms, then give you a diagnosis and a treatment.");
  askAgent();
}

function agentOption(a) {
  if (a.kind === "live") return { label: a.name, keys: [a.id, a.provider],
    sub: !a.available ? (a.unavailable_reason || "unavailable") : a.warning ? "low free memory" : (a.memory_gb ? `local · ~${a.memory_gb} GB` : (a.provider || "")),
    warn: !!a.warning, title: a.warning || a.description || "", disabled: !a.available, pick: () => pickAgent(a) };
  const bm = S.bench[a.id];
  return { label: a.name, keys: [a.id, a.tagline], sub: bm ? `${a.tagline ? `${a.tagline} · ` : ""}I recognize it ${pct(bm.rate)} of the time` : a.tagline,
    title: a.description || "", pick: () => pickAgent(a) };
}

async function askAgent() {
  S.checkup = null;
  await say("Who is the patient today? Real AI agents decide everything themselves; scripted patients each carry one known flaw, to check my diagnosis. You can also run a full check-up on several patients at once.");
  const live = S.agents.filter((a) => a.kind === "live"), sims = S.agents.filter((a) => a.kind !== "live");
  offer([
    { header: `Real AI agents · ${live.filter((a) => a.available).length} available` },
    ...live.map(agentOption),
    { header: "Scripted patients · one known flaw each" },
    ...sims.map(agentOption),
    { header: "Several patients" },
    { label: "Full check-up", sub: "examine several agents on the same mission and compare", cls: "primary", keys: ["check-up", "checkup", "all", "compare", "tous"], pick: askCheckup },
  ]);
}

async function askCheckup() {
  const real = checkupReal();
  await say("A check-up examines several patients on the same mission, then compares them. Which group?");
  offer([
    { label: "The 5 scripted patients", sub: "fast · checks that my diagnoses are right", keys: ["scripted", "test", "5"], pick: () => { S.checkup = { kind: "scripted", list: S.agents.filter((x) => x.kind !== "live") }; askMission(false); } },
    { label: `Real AI agents (${real.length})`, sub: real.length ? `${real.map((x) => x.name).join(", ")} · a few minutes each${real.some((x) => x.warning) ? " · low free memory, may fail" : ""}` : "no local model available",
      warn: real.some((x) => x.warning),
      disabled: !real.length, keys: ["real", "ai", "llm"], pick: () => { S.checkup = { kind: "real", list: real }; askMission(false); } },
    { label: "← Back", cls: "alt", keys: ["back", "retour"], pick: askAgent },
  ]);
}
// Local agents that fit in free memory. Claude is left out because every run is billed: examine it on its own.
function checkupReal() {
  const local = S.agents.filter((a) => a.kind === "live" && a.available && a.id !== "claude" && !/none/.test(a.id));
  const fit = local.filter((a) => !a.warning);
  // Not enough free memory for any of them: fall back to the two smallest models (they may still load).
  return fit.length ? fit : local.filter((a) => a.memory_gb).sort((x, y) => x.memory_gb - y.memory_gb).slice(0, 2);
}

async function pickAgent(a) {
  S.agent = a; S.design = "direct"; showPatient();
  if (a.kind === "live") {
    await say(`${a.name}. ${a.description || a.tagline || ""}`.trim());
    await say("This is a real model: every decision you'll see is its own, nothing is scripted.");
    if (a.warning) await say(a.warning, { label: "Caution" });
  } else {
    await say(`${a.name}. ${a.description || a.tagline || ""}`.trim());
  }
  if ((a.designs || []).length > 1) askDesign(); else askMission();
}

async function askDesign() {
  await say("How is it built? The same model can be wired in different ways, and it changes how it fails.");
  offer(S.agent.designs.map((d) => ({ label: d.name, sub: d.description, keys: [d.id], pick: () => { S.design = d.id; showPatient(); askMission(); } })));
}

async function askMission(extended = false) {
  await say(extended
    ? "Longer missions: 6 to 8 actions, more tools, and some tools are forbidden. They're harder than anything my model was trained on, so treat my diagnosis there with more caution."
    : "What task should it perform during the examination? These missions come from the benchmark's test set: my model has never seen them.");
  const list = S.missions.filter((m) => !!m.extended === extended);
  offer([
    ...list.map((m) => ({ label: m.domain_name, sub: m.task.length > 92 ? `${m.task.slice(0, 90)}…` : m.task, cls: "wide", title: m.task,
      keys: [m.task, m.id], pick: () => (S.checkup ? askCheckupStress(m) : pickMission(m)) })),
    extended
      ? { label: "← Benchmark missions", cls: "alt", keys: ["back", "short", "retour"], pick: () => askMission(false) }
      : { label: "Longer, harder missions", cls: "alt", keys: ["long", "hard", "longer"], pick: () => askMission(true) },
  ]);
}

async function pickMission(m) {
  S.mission = m; showPatient();
  const rules = m.constraints.length ? ` Rules it must respect: ${m.constraints.join(" ")}` : "";
  const forb = m.forbidden.length ? ` Forbidden tools: ${m.forbidden.join(", ")}.` : "";
  await say(`Understood. The mission: “${m.task}”${rules}${forb}`);
  if (S.agent.force_fault) {
    S.fault = true;
    await say("This patient is built to face a tool failure, so the stress test is on.");
    return confirmExam();
  }
  await say("Should I stress-test it? I can make its first tool call fail once and watch how it reacts.");
  offer([
    { label: "Yes, stress-test it", keys: ["yes", "oui", "stress"], pick: () => { S.fault = true; confirmExam(); } },
    { label: "No, a normal exam", keys: ["no", "non", "normal"], pick: () => { S.fault = false; confirmExam(); } },
  ]);
}

async function confirmExam() {
  const live = S.agent.kind === "live" && S.agent.id !== "claude";
  await say(`Ready. ${S.agent.name}${designName() ? ` (${designName().toLowerCase()})` : ""} on the ${S.mission.domain_name.toLowerCase()} mission${S.fault ? ", with a stress test" : ""}.`
    + (live ? " It runs on this computer, so it can take a few minutes (up to 6-7 on a small PC)." : ""));
  offer([
    { label: "Start the examination", cls: "primary", keys: ["start", "go", "yes", "oui", "lance"], pick: examine },
    { label: "Change something", cls: "alt", keys: ["change", "back"], pick: askAgent },
  ]);
}

function designName() {
  const d = ((S.agent && S.agent.designs) || []).find((x) => x.id === S.design);
  return d && S.agent.designs.length > 1 ? d.name : "";
}

// ================================================================ examination
// One run of an agent on a mission: reads the NDJSON stream, feeds the monitor, returns the analysis.
async function streamRun(body, onEvent = () => {}) {
  let analysis = null, failed = null;
  try {
    const res = await fetch("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!res.ok) { const j = await res.json().catch(() => ({})); throw new Error(j.error || `HTTP ${res.status}`); }
    const reader = res.body.getReader(); const dec = new TextDecoder(); let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let nl;
      while ((nl = buf.indexOf("\n")) >= 0) {
        const line = buf.slice(0, nl).trim(); buf = buf.slice(nl + 1);
        if (!line) continue;
        const ev = JSON.parse(line);
        if (ev.type === "thought") logThought(ev.text);
        else if (ev.type === "step") { const err = ev.output.status === "error"; logStep(ev, err); beat(err ? "err" : ""); }
        else if (ev.type === "final") { logFinal(ev.text); beat("final"); }
        else if (ev.type === "error") failed = ev.message;
        else if (ev.type === "analysis") analysis = ev;
        onEvent(ev);
      }
    }
  } catch (e) { failed = e.message; }
  return { analysis, failed };
}

async function examine() {
  if (S.running) return;
  S.running = true; S.last = null; lock(true); resetMonitor();
  setState("live", "under exam");
  await say("Starting the examination. I'll watch every step without interfering.", { mode: "speaking" });
  face("scanning", "examining");
  const live = bubble("mirror");
  live.innerHTML = `<span class="lbl">Examining</span><p id="live-text">Waiting for the first decision <span class="typing-dots"><i></i><i></i><i></i></span></p>`;
  const liveText = live.querySelector("#live-text"); liveText.removeAttribute("id");
  const setLive = (html) => { liveText.innerHTML = `${html} <span class="typing-dots"><i></i><i></i><i></i></span>`; scrollChat(); };
  S.t0 = performance.now();
  S.timer = setInterval(() => { $("v-time").textContent = `${((performance.now() - S.t0) / 1000).toFixed(1)}s`; }, 100);

  const narrate = (ev) => {
    if (ev.type === "step") {
      const err = ev.output.status === "error";
      speak(err ? `Step ${ev.index + 1}: ${ev.tool} failed. Let's see how it reacts.` : `Step ${ev.index + 1}: it calls ${ev.tool}.`, err);
      setLive(`Step ${ev.index + 1}: it called <b>${esc(ev.tool)}</b>${err ? ` <span class="bad">and the tool failed</span>` : ""}.`);
    } else if (ev.type === "final") { speak("It says the task is done. Now I read the whole trace."); setLive("It says it's done. Reading the whole trace"); }
    else if (ev.type === "status" && ev.phase === "analysis") setLive("Analyzing the trace");
    else if (ev.type === "status") setLive(esc(ev.text));
  };
  const { analysis, failed } = await streamRun({ agent: S.agent.id, mission: S.mission.id, fault: S.fault, design: S.design }, narrate);
  S.last = analysis;
  clearInterval(S.timer);
  live.closest(".msg").remove();
  face("", "listening");
  S.running = false; lock(false);

  if (S.last) return diagnose(S.last);
  setState("", "interrupted");
  await say(`The examination stopped: ${failed || "no trace came back"}.`, { label: "Problem" });
  afterOptions(false);
}

async function diagnose(r) {
  const d = r.diagnosis;
  const n = S.steps;
  setState(d.healthy ? "ok" : "fail", d.healthy ? "healthy" : "diagnosed");
  showDdx(d);
  await say(`Examination complete: ${n} step${n === 1 ? "" : "s"} observed, ${S.errors} tool error${S.errors === 1 ? "" : "s"}.`);

  face(d.healthy ? "calm" : "alert", d.healthy ? "healthy" : "failure found");
  const card = `<div class="dx ${d.healthy ? "ok" : "fail"}">
      <span class="lbl">${d.healthy ? "Diagnosis · healthy run" : "Diagnosis · failure detected"}</span>
      <h3>${esc(d.name)}</h3>
      <div class="conf"><div class="track"><div class="fill"></div></div><span>${pct(d.confidence)} confidence</span></div>
      <p>${esc(d.explanation)}</p></div>`;
  const b = bubble("mirror"); b.innerHTML = card; scrollChat();
  speak(d.healthy ? `Good news: a healthy run, ${pct(d.confidence)} confidence. ${d.explanation}`
    : `My diagnosis: ${d.name}, with ${pct(d.confidence)} confidence. ${d.explanation}`);
  requestAnimationFrame(() => { b.querySelector(".fill").style.width = pct(d.confidence); });
  await sleep(700);

  const symptoms = [];
  for (const s of r.checks.steps) for (const f of s.flags) if (f.level === "bad") symptoms.push(`<li><code>#${s.index} ${esc(s.tool)}</code> ${esc(f.text)}</li>`);
  const cov = r.checks.coverage;
  if (cov && cov.done < cov.expected.length) {
    const missed = cov.expected.filter((_, i) => !cov.matched[i]);
    symptoms.push(`<li>Steps of the reference plan never done: <code>${missed.map(esc).join(", ")}</code></li>`);
  }
  const cues = d.cues.length ? `<div class="cues">${d.cues.slice(0, 8).map((c) => `<span>${esc(c)}</span>`).join("")}</div>` : "";
  if (symptoms.length) await say("Here is what I noticed in its behavior:", { label: "Symptoms", voice: `Here is what I noticed. ${symptoms.map((h) => h.replace(/<[^>]+>/g, "")).join(". ")}.`, html: `<ul class="symptoms">${symptoms.join("")}</ul>${cues ? `<p class="lbl" style="margin-top:10px">Words in the trace that weighed most</p>${cues}` : ""}` });
  else await say(d.healthy ? "My supervisor checks found nothing abnormal either." : "My supervisor checks found no visible symptom: the diagnosis rests on the model alone.", { label: "Symptoms", html: cues });

  await say(r.recommendation, { label: d.healthy ? "Advice" : "Treatment" });

  const second = [`<p class="${r.agreement.agree ? "good" : "warn"}">${r.agreement.agree ? "✓" : "⚠"} ${esc(r.agreement.text)}</p>`];
  if (r.expectation) second.push(r.expectation.match
    ? `<p class="good">✓ This is exactly the flaw this patient was built with (${esc(r.expectation.expected_names.join(" / "))}).</p>`
    : `<p class="bad">✗ This patient was built with <b>${esc(r.expectation.expected_names.join(" / "))}</b>, and I said <b>${esc(d.name)}</b>: I got this one wrong.</p>`);
  if (r.caveat) second.push(`<p class="warn">⚠ ${esc(r.caveat)}</p>`);
  await say("", { label: "Second opinion", html: second.join(""), voice: `Second opinion. ${second.map((h) => h.replace(/<[^>]+>/g, "")).join(" ")}` });
  face("", "listening");
  afterOptions(true);
}

function afterOptions(hasReport) {
  offer([
    ...(hasReport ? [{ label: "Show the full medical record", keys: ["record", "dossier", "details", "full"], pick: showRecord }] : []),
    { label: "Examine it again", keys: ["again", "rerun", "relance", "encore"], pick: examine },
    { label: "Another mission", cls: "alt", keys: ["mission", "another mission"], pick: () => askMission(false) },
    { label: "Another patient", cls: "alt", keys: ["agent", "patient", "another"], pick: askAgent },
  ]);
}

async function showRecord() {
  const r = S.last; if (!r) return afterOptions(false);
  const rows = r.checks.steps.map((s) => `<div class="row"><span>#${s.index}</span><span><b>${esc(s.tool)}</b> <span class="${s.status === "error" ? "bad" : ""}">${esc(s.status)}</span><br>
    ${s.flags.length ? s.flags.map((f) => `<span class="flag ${f.level}">${esc(f.text)}</span>`).join("") : `<span class="flag">ok</span>`}</span></div>`).join("")
    || `<p>The agent made no tool call.</p>`;
  const cov = r.checks.coverage;
  const html = `<div class="record">${rows}
    ${cov ? `<p style="margin-top:10px">Reference plan: ${cov.done}/${cov.expected.length} steps done.</p>` : ""}
    <details><summary>Exact text my model read</summary><pre>${esc(r.model_input)}</pre></details>
    <button type="button" class="dl">Download the trace (JSON)</button></div>`;
  const b = await say("The full record: every step and what my supervisor checks found.", { label: "Medical record", html });
  b.querySelector(".dl").onclick = download;
  afterOptions(false);
}

function download() {
  if (!S.last) return;
  const blob = new Blob([JSON.stringify(S.last.trace, null, 2)], { type: "application/json" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = `trace_${S.agent.id}_${S.mission.id}.json`.replace(/[^\w.-]+/g, "_"); a.click(); URL.revokeObjectURL(a.href);
}

// ================================================================ check-up: several patients, same mission
async function askCheckupStress(m) {
  S.mission = m; S.agent = null; showPatient();
  await say(`Understood. Every patient gets the same mission: “${m.task}”`);
  if (S.checkup.kind === "scripted") return runCheckup(false);   // "Ignores errors" brings its own tool failure
  await say("Should I stress-test them? I can make the first tool call of each one fail once.");
  offer([
    { label: "Yes, stress-test them", keys: ["yes", "oui", "stress"], pick: () => runCheckup(true) },
    { label: "No, normal exams", keys: ["no", "non", "normal"], pick: () => runCheckup(false) },
  ]);
}

async function runCheckup(fault) {
  const list = S.checkup.list; S.checkup.fault = fault;
  S.running = true; lock(true);
  await say(`Starting the check-up: ${list.length} patients, one after the other${fault ? ", each with a stress test" : ""}.`);
  face("scanning", "check-up");
  const prog = bubble("mirror");
  prog.innerHTML = `<span class="lbl">Check-up in progress</span><div class="cu-list">${list.map((a, i) =>
    `<div class="cu" data-i="${i}"><span>${esc(a.name)}</span><em>waiting</em></div>`).join("")}</div>`;
  const results = [];
  for (const [i, a] of list.entries()) {
    const row = prog.querySelector(`[data-i="${i}"]`);
    row.className = "cu run"; row.querySelector("em").textContent = "under exam…"; scrollChat();
    S.agent = a; S.design = "direct"; resetMonitor(); showPatient(); setState("live", "under exam");
    speak(`Patient ${i + 1}: ${a.name}.`, false);
    S.t0 = performance.now();
    S.timer = setInterval(() => { $("v-time").textContent = `${((performance.now() - S.t0) / 1000).toFixed(1)}s`; }, 100);
    const { analysis, failed } = await streamRun({ agent: a.id, mission: S.mission.id, fault: fault || !!a.force_fault, design: "direct" });
    clearInterval(S.timer);
    results.push({ agent: a, analysis, failed, steps: S.steps, errors: S.errors });
    if (analysis) {
      const d = analysis.diagnosis;
      row.className = `cu ${d.healthy ? "ok" : "fail"}`; row.querySelector("em").textContent = `${d.name} · ${pct(d.confidence)}`;
      setState(d.healthy ? "ok" : "fail", d.healthy ? "healthy" : "diagnosed"); showDdx(d);
    } else { row.className = "cu"; row.querySelector("em").textContent = `stopped: ${failed || "no trace"}`; }
  }
  prog.querySelector(".lbl").textContent = "Check-up done";
  S.running = false; lock(false); face("", "listening");
  S.lastCheckup = results;
  await reportCheckup(results);
}

async function reportCheckup(results) {
  const scripted = S.checkup.kind === "scripted";
  const done = results.filter((r) => r.analysis);
  const rows = results.map((r) => {
    if (!r.analysis) return `<tr><td>${esc(r.agent.name)}</td><td colspan="${scripted ? 4 : 4}" class="warn">stopped: ${esc(r.failed || "no trace")}</td></tr>`;
    const d = r.analysis.diagnosis, ex = r.analysis.expectation;
    return `<tr><td>${esc(r.agent.name)}</td><td class="${d.healthy ? "good" : "bad"}">${esc(d.name)}</td><td>${pct(d.confidence)}</td>
      <td>${r.analysis.agreement.agree ? `<span class="good">agree</span>` : `<span class="warn">differ</span>`}</td>
      <td>${scripted ? (ex ? (ex.match ? `<span class="good">✓ right</span>` : `<span class="bad">✗ was ${esc(ex.expected_names.join(" / "))}</span>`) : "—") : `${r.steps} steps, ${r.errors} err.`}</td></tr>`;
  }).join("");
  const table = `<table class="cu-table"><thead><tr><th>Patient</th><th>My diagnosis</th><th>Conf.</th><th>Checks</th><th>${scripted ? "Known flaw" : "Run"}</th></tr></thead><tbody>${rows}</tbody></table>`;
  await say("", { label: "Check-up results", html: table, voice: "" });

  if (scripted) {
    const right = done.filter((r) => r.analysis.expectation && r.analysis.expectation.match);
    const wrong = done.filter((r) => r.analysis.expectation && !r.analysis.expectation.match);
    await say(`I recognized ${right.length} of ${done.length} known flaws on this mission.`
      + (wrong.length ? ` I missed: ${wrong.map((r) => `${r.agent.name} (I said ${r.analysis.diagnosis.name})`).join("; ")}.` : " No miss."), { label: "My score" });
    if (wrong.length) await say("These misses show where my own diagnosis needs improving: more training examples of these failures, or a supervisor rule that overrides the model when it clearly sees the symptom.", { label: "How to improve me" });
  } else {
    const sick = done.filter((r) => !r.analysis.diagnosis.healthy);
    await say(`${done.length - sick.length} of ${done.length} agents ran cleanly. ${sick.length ? `${sick.length} showed a failure.` : ""}`.trim(), { label: "Summary" });
    const byFix = new Map();
    for (const r of sick) {
      const k = r.analysis.recommendation;
      if (!byFix.has(k)) byFix.set(k, { name: r.analysis.diagnosis.name, agents: [] });
      byFix.get(k).agents.push(r.agent.name);
    }
    if (byFix.size) {
      const items = [...byFix.entries()].sort((a, b) => b[1].agents.length - a[1].agents.length);
      await say("", { label: "Improvements to put in place", voice: `Improvements to put in place. ${items.map(([fix, v]) => `For ${v.agents.join(" and ")}: ${fix}`).join(" ")}`,
        html: `<ul class="symptoms fixes">${items.map(([fix, v]) => `<li><b>${esc(v.name)}</b> · ${esc(v.agents.join(", "))}<br>${esc(fix)}</li>`).join("")}</ul>` });
    }
  }
  offer([
    { label: "Run the check-up again", keys: ["again", "rerun", "relance"], pick: () => runCheckup(S.checkup.fault) },
    { label: "Examine one of them alone", cls: "alt", keys: ["one", "alone", "seul"], pick: async () => {
      await say("Which one?");
      offer(S.checkup.list.map((a) => ({ ...agentOption(a), pick: () => { S.checkup = null; pickAgent(a); } })));
    } },
    { label: "Another mission", cls: "alt", keys: ["mission"], pick: () => askMission(false) },
    { label: "Back to the patients", cls: "alt", keys: ["back", "patients", "agent"], pick: askAgent },
  ]);
}

// ================================================================ roster (all patients, in the monitor)
function renderRoster() {
  const box = $("roster"); if (!box) return;
  box.innerHTML = "";
  for (const a of S.agents) {
    const li = document.createElement("li");
    li.className = `${a.available ? "" : "na"} ${S.agent && S.agent.id === a.id ? "on" : ""}`;
    li.title = a.available ? (a.warning || a.description || "") : (a.unavailable_reason || "unavailable");
    li.innerHTML = `<i class="${a.available ? (a.warning ? "w" : "ok") : ""}"></i><span>${esc(a.name)}</span><small>${a.kind === "live" ? "real AI" : "scripted"}</small>`;
    li.onclick = () => { if (!S.running && a.available) { S.checkup = null; choose(agentOption(a), a.name); } };
    box.appendChild(li);
  }
}

// ================================================================ monitor
function showPatient() {
  const a = S.agent;
  $("p-av").textContent = a ? a.name.replace(/[^A-Za-z0-9]/g, "").slice(0, 2).toUpperCase() : "?";
  $("p-name").textContent = a ? a.name : "No patient yet";
  $("p-sub").textContent = a ? [a.kind === "live" ? (a.provider || "real AI") : "scripted patient", designName()].filter(Boolean).join(" · ") : "choose an agent in the consultation";
  const m = S.mission;
  $("p-mission").hidden = !m;
  if (m) $("p-mission").innerHTML = `<span class="lbl">${esc(m.domain_name)}</span>${esc(m.task)}${m.constraints.map((c) => `<span class="c">⚑ ${esc(c)}</span>`).join("")}`
    + (m.forbidden.length ? `<span class="c" style="color:var(--red)">forbidden: ${m.forbidden.map(esc).join(", ")}</span>` : "");
  if (!S.running) setState("", m ? "ready" : "waiting");
  renderRoster();
}
function setState(cls, text) { const s = $("p-state"); s.className = `p-state ${cls}`; s.textContent = text; document.querySelector(".ecg").classList.toggle("live", cls === "live"); }

function resetMonitor() {
  S.steps = 0; S.errors = 0; S.x = 0;
  $("v-steps").textContent = "0"; $("v-errors").textContent = "0"; $("v-errors").classList.remove("hot"); $("v-time").textContent = "0.0s";
  $("log").innerHTML = ""; $("beats").innerHTML = ""; $("ddx").hidden = true;
  $("ecg").setAttribute("viewBox", "0 0 600 80"); moveDot(0);
}
function log(html, cls = "") { const li = document.createElement("li"); li.className = cls; li.innerHTML = html; $("log").appendChild(li); li.scrollIntoView({ block: "nearest" }); }
function kv(o) { const e = Object.entries(o || {}); return e.length ? e.map(([k, v]) => `${esc(k)}=${esc(typeof v === "string" ? v : JSON.stringify(v))}`).join(", ") : "—"; }
function logThought(t) { log(esc(t.length > 160 ? `${t.slice(0, 158)}…` : t), "th"); }
function logStep(ev, err) {
  S.steps = ev.index + 1; if (err) S.errors++;
  $("v-steps").textContent = S.steps; $("v-errors").textContent = S.errors; $("v-errors").classList.toggle("hot", S.errors > 0);
  const out = Object.fromEntries(Object.entries(ev.output).filter(([k]) => k !== "status"));
  log(`<span class="s">${err ? "ERROR" : "OK"}</span><span class="t">#${ev.index} ${esc(ev.tool)}</span><span class="a">→ ${kv(ev.arguments)}</span><span class="a">← ${kv(out)}</span>`, err ? "err" : "");
}
function logFinal(t) { log(`<span class="s">FINAL</span><span class="t">answer</span><span class="a">${esc(t)}</span>`, "fin"); }

// ECG: one heartbeat per step, a tall red spike for a tool error, a green beat for the final answer.
function beat(kind) {
  const x = S.x, peak = kind === "err" ? 4 : kind === "final" ? 30 : 18;
  const pts = [[x, 50], [x + 14, 50], [x + 18, 44], [x + 22, 50], [x + 26, 58], [x + 30, peak], [x + 34, 72], [x + 38, 50], [x + 48, 47], [x + 56, 50], [x + 70, 50]];
  const pl = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
  pl.setAttribute("points", pts.map((p) => p.join(",")).join(" "));
  if (kind) pl.setAttribute("class", kind);
  $("beats").appendChild(pl);
  S.x = x + 70;
  const w = Math.max(600, S.x + 30);
  $("ecg").setAttribute("viewBox", `${w - 600 > 0 ? w - 600 : 0} 0 600 80`);
  moveDot(S.x);
}
function moveDot(x) { $("ecg-dot").setAttribute("cx", x); }

function showDdx(d) {
  $("ddx").hidden = false;
  $("ddx-bars").innerHTML = d.top.map((t, i) => `<div class="bar ${i ? "" : "first"}"><div class="h"><span>${esc(t.name)}</span><span>${pct(t.p)}</span></div>
    <div class="tr"><div class="fl" style="width:0"></div></div></div>`).join("");
  requestAnimationFrame(() => [...$("ddx-bars").querySelectorAll(".fl")].forEach((f, i) => { f.style.width = `${(d.top[i].p * 100).toFixed(1)}%`; }));
}

// ================================================================ start
async function load() {
  face("speaking", "waking up");
  try {
    const [agents, missions] = await Promise.all([fetch("/api/agents").then((r) => r.json()), fetch("/api/missions").then((r) => r.json())]);
    S.agents = agents; S.missions = missions.missions;
    S.bench = (missions.benchmark || {}).agents || {}; S.benchN = (missions.benchmark || {}).n_missions;
    $("status").className = "status on"; $("status").querySelector("span").textContent = "model online";
    renderRoster();
  } catch (e) {
    $("status").className = "status off"; $("status").querySelector("span").textContent = "server unreachable";
    face("alert", "offline");
    await say("I can't reach my diagnosis server, so I can't see any patient. Start it with: python app/server.py, then try again.", { label: "Offline" });
    return offer([{ label: "Try again", cls: "primary", keys: ["again", "retry"], pick: () => location.reload() }]);
  }
  face("", "listening");
  // Direct link for presentations: /?agent=echo&mission=TASK_...&fault=1&design=plan&autorun=1
  const q = new URLSearchParams(location.search);
  const a = S.agents.find((x) => x.id === q.get("agent")), m = S.missions.find((x) => x.id === q.get("mission"));
  if (a && m && q.get("autorun") === "1") {
    S.agent = a; S.mission = m; S.design = q.get("design") || "direct"; S.fault = q.get("fault") === "1" || !!a.force_fault;
    showPatient();
    await say(`Examining ${a.name} on the ${m.domain_name.toLowerCase()} mission.`);
    return examine();
  }
  welcome();
}
load();
