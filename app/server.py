"""AGENT MIRROR: web demo server (HTTP API + JavaScript interface).

Run from the project root:
    python app/server.py              then open http://localhost:8000
    python app/server.py --port 8080

Two pages:
    /           live demo: pick an agent and a mission, watch the agent work, read the diagnosis
    /lab.html   trace lab: edit an example trace step by step and see the diagnosis change

Architecture:
    browser (app/web: HTML + CSS + JavaScript)
        │  GET  /api/agents     -> agents that can be watched (simulated + live Claude)
        │  GET  /api/missions   -> missions (held-out test traces) and the agents' benchmark
        │  POST /api/run        -> {agent, mission, fault}: NDJSON stream of the run, then the analysis
        │  GET  /api/info       -> model description and report scores
        │  GET  /api/examples   -> the example traces, ready to edit
        │  POST /api/diagnose   -> {slug, steps}: diagnosis of the edited trace
        ▼
    this server (Python standard library, no extra dependency)
        ▼
    agent_mirror.predict.AgentMirror: same model and same preprocessing as notebook 04
    (checked by tests/test_demo.py)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# ---------------------------------------------------------------- access to the project code
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
WEB_DIR = APP_DIR / "web"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from agent_mirror.predict import CATEGORY_INFO, INVISIBLE_CATEGORIES, AgentMirror  # noqa: E402
from agent_mirror.preprocess import model_text  # noqa: E402
from agents import agents_catalogue, load_benchmark, load_missions, run_agent  # noqa: E402
from analysis import analyze  # noqa: E402
from labels import display_name  # noqa: E402
from trace_form import FormError, form_to_trace, trace_to_form  # noqa: E402

CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
                 ".js": "application/javascript; charset=utf-8", ".svg": "image/svg+xml",
                 ".png": "image/png", ".ico": "image/x-icon"}


# ---------------------------------------------------------------- loading (once)
def load_examples() -> dict:
    examples = {}
    for f in sorted((APP_DIR / "examples").glob("*.json")):
        ex = json.loads(f.read_text(encoding="utf-8"))
        ex["slug"] = f.stem
        examples[f.stem] = ex
    return examples


def report_scores() -> dict:
    """Baseline macro-F1 per split (summary written by notebook 04)."""
    for p in [ROOT / "models" / "summary.csv", ROOT / "notebooks" / "baseline_outputs" / "summary.csv"]:
        if p.exists():
            with p.open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            task_col = "task" if rows and "task" in rows[0] else "tâche"   # column name before/after translation
            return {r["split"]: float(r["macro_F1"]) for r in rows if r[task_col].startswith("AFB")}
    return {}


MODEL = AgentMirror(load_encoder=False)
EXAMPLES = load_examples()
MISSIONS = load_missions()
BENCHMARK = load_benchmark()
STEP_DELAY = 0.6          # seconds between the steps of a simulated agent (the live feel); 0 in tests

DOMAIN_NAME = {"logistics": "Logistics", "financial_administration": "Finance", "customer_support": "Customer support",
               "research_assistance": "Research", "calendar_scheduling": "Calendar", "software_development": "Software",
               "project_management": "Project management", "ecommerce": "E-commerce",
               "file_document_processing": "Documents", "database_operations": "Databases"}


# ---------------------------------------------------------------- API logic
def info() -> dict:
    b = MODEL.baseline
    return {"model": b.name, "n_features": int(b.n_features), "n_classes": len(b.classes),
            "classes": [{"label": c, "name": display_name(c)} for c in b.classes],
            "scores": report_scores(),
            "invisible": [{"label": c, "name": display_name(c)} for c in INVISIBLE_CATEGORIES],
            "view": "strict"}


def public_examples() -> list:
    out = []
    for ex in EXAMPLES.values():
        form = trace_to_form(ex["trace"])
        out.append({"slug": ex["slug"], "title": ex["title"], "story": ex.get("story", ""),
                    "truth": ex.get("truth"), "truth_name": display_name(ex.get("truth")), "note": ex.get("note", ""),
                    "task": form["task"], "constraints": [c for c in form["constraints"].splitlines() if c],
                    "tools": [t for t in form["tools"].splitlines() if t], "steps": form["steps"]})
    return out


def diagnose(payload: dict) -> dict:
    """Rebuild the trace (original example + edited steps) and diagnose it."""
    ex = EXAMPLES.get(payload.get("slug"))
    if ex is None:
        raise FormError("Unknown example.")
    form = trace_to_form(ex["trace"])
    form["steps"] = payload.get("steps") or []
    trace = form_to_trace(form)                     # raises FormError if a JSON field is malformed
    if not trace["agent_trajectory"]:
        raise FormError("The trace contains no step.")

    t0 = time.perf_counter()
    res = MODEL.diagnose(trace)
    total_ms = 1000 * (time.perf_counter() - t0)
    b = res["baseline"]

    modified = model_text(trace) != model_text(ex["trace"])
    truth = None if modified else ex.get("truth")
    if truth is None:
        verdict = None
    elif truth == b["prediction"]:
        verdict = "correct"
    elif truth in INVISIBLE_CATEGORIES:
        verdict = "invisible"
    else:
        verdict = "wrong"

    top = sorted(b["probas"].items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {
        "prediction": b["prediction"], "name": display_name(b["prediction"]),
        "explanation": CATEGORY_INFO.get(b["prediction"], ""),
        "confidence": b["probas"][b["prediction"]],
        "top": [{"label": c, "name": display_name(c), "p": p} for c, p in top],
        "terms": [t for t, _ in b["top_terms"]],
        "model": b["model"], "model_ms": b["ms"], "pipeline_ms": round(total_ms, 1),
        "modified": modified, "truth": truth, "truth_name": display_name(truth), "verdict": verdict,
        "note": ex.get("note", "") if not modified else "",
        "model_input": res["model_input"], "n_steps": len(trace["agent_trajectory"]),
    }


def public_missions() -> dict:
    out = []
    for m in MISSIONS.values():
        env = m["environment"]
        out.append({"id": m["id"], "domain": m["domain"], "domain_name": DOMAIN_NAME.get(m["domain"], m["domain"]),
                    "task": m["task"], "constraints": env.get("user_constraints") or [],
                    "tools": env.get("available_tools") or [], "n_plan": len(m["plan"]),
                    "extended": m.get("extended", False),
                    "forbidden": [t for t in env.get("available_tools") or [] if t not in (env.get("tool_permissions") or [])]})
    return {"missions": out, "benchmark": BENCHMARK}


def run_events(payload: dict, client=None):
    """Events of a run: the agent's thoughts and steps, then {"type": "analysis"}. Raises FormError on bad input."""
    mission = MISSIONS.get(payload.get("mission"))
    if mission is None:
        raise FormError("Unknown mission.")
    agent_id = payload.get("agent")
    agent = next((a for a in agents_catalogue() if a["id"] == agent_id), None)
    if agent is None:
        raise FormError("Unknown agent.")
    if not agent["available"]:
        raise FormError(agent.get("unavailable_reason") or "Agent not available.")
    fault = bool(payload.get("fault"))
    design = payload.get("design") or "direct"

    def gen():
        yield {"type": "start", "agent": agent_id, "mission": mission["id"], "design": design if agent.get("designs") else None,
               "fault": fault or bool(agent.get("force_fault"))}
        trace = None
        try:
            for ev in run_agent(agent_id, mission, fault, client=client, design=design):
                if ev["type"] == "done":
                    trace = ev["trace"]
                    continue
                if ev["type"] == "step" and agent["kind"] == "simulated" and STEP_DELAY:
                    time.sleep(STEP_DELAY)
                yield ev
        except Exception as e:  # API error, network... : reported, never a crash
            yield {"type": "error", "message": str(e) if isinstance(e, RuntimeError) else f"{type(e).__name__}: {e}"}
            return
        if trace is None:
            return
        yield {"type": "status", "phase": "analysis", "text": "AGENT MIRROR is analyzing the trace..."}
        expected = agent.get("expected")
        if expected and fault and agent_id == "atlas":
            expected = None                    # Atlas facing a tool error: the right answer is not scripted
        report = analyze(MODEL, trace, mission["plan"], expected)
        yield {"type": "analysis", "trace": trace, **report}
    return gen()


# ---------------------------------------------------------------- HTTP server
class Handler(BaseHTTPRequestHandler):
    server_version = "AgentMirror/1.0"

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, data):
        self._send(code, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/info":
            return self._json(200, info())
        if path == "/api/examples":
            return self._json(200, public_examples())
        if path == "/api/agents":
            return self._json(200, agents_catalogue())
        if path == "/api/missions":
            return self._json(200, public_missions())
        # interface files (app/web), never outside this folder
        file = (WEB_DIR / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if WEB_DIR.resolve() in file.parents and file.is_file():
            return self._send(200, file.read_bytes(), CONTENT_TYPES.get(file.suffix, "application/octet-stream"))
        self._json(404, {"error": "not found"})

    def _stream(self, events):
        """NDJSON: one JSON event per line, sent as soon as it is ready."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        for ev in events:
            self.wfile.write((json.dumps(ev, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

    def do_POST(self):
        if self.path not in ("/api/diagnose", "/api/run"):
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/run":
                return self._stream(run_events(payload))
            self._json(200, diagnose(payload))
        except FormError as e:
            self._json(400, {"error": str(e)})
        except ValueError:
            self._json(400, {"error": "Invalid JSON request."})

    def log_message(self, fmt, *args):      # short log line in the terminal
        sys.stderr.write(f"  {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="AGENT MIRROR web demo")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    ap.add_argument("--lan", action="store_true",
                    help="also accept connections from other devices on the same network (phone, other PC)")
    args = ap.parse_args()
    httpd = ThreadingHTTPServer(("0.0.0.0" if args.lan else "127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"AGENT MIRROR running. Open in your browser:  {url}   (Ctrl+C to stop)")
    if args.lan:
        import socket
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(("10.255.255.255", 1))
                print(f"From another device on the same network:  http://{s.getsockname()[0]}:{args.port}/")
        except OSError:
            pass
    if not args.no_browser:
        import webbrowser
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
