"""AGENT MIRROR: web demo server (HTTP API + JavaScript interface).

Run from the project root:
    python app/server.py              then open http://localhost:8000
    python app/server.py --port 8080

Architecture:
    browser (app/web: HTML + CSS + JavaScript)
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
        # interface files (app/web), never outside this folder
        file = (WEB_DIR / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if WEB_DIR.resolve() in file.parents and file.is_file():
            return self._send(200, file.read_bytes(), CONTENT_TYPES.get(file.suffix, "application/octet-stream"))
        self._json(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/diagnose":
            return self._json(404, {"error": "not found"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(length) or b"{}")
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
    args = ap.parse_args()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"AGENT MIRROR running: http://localhost:{args.port}   (Ctrl+C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
