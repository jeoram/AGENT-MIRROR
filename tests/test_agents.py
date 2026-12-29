"""Tests of the live agent demo (app/agents.py, app/analysis.py, POST /api/run).

Run from the project root:   python -m pytest tests -q

  1. Honest missions   : every mission is a test-split trace without failure, absent from train.
  2. Faithful sandbox  : the sandbox answers like the benchmark (reference output, permission,
                         missing argument, one injected transient error then success).
  3. Scripted behaviors: each simulated agent produces the trace its description promises.
  4. Supervisor checks : the rules find the error / repeat / missing step of each behavior.
  5. Benchmark file    : app/missions/benchmark.json matches a fresh recomputation.
  6. Claude loop       : the tool-use loop (with a fake client, no network, no cost) turns
                         every tool call into a trace step and stops on the final answer.
  7. HTTP stream       : POST /api/run streams NDJSON events and ends with the analysis.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from agents import (SIMULATED_AGENTS, TRANSIENT, Sandbox, fault_tool, load_benchmark,  # noqa: E402
                    load_missions, run_claude, simulated_trace)

RAW = ROOT / "data" / "raw" / "agent_failure_bench"
BASE_MODEL = ROOT / "notebooks" / "baseline_outputs" / "baseline_afb_failure_category.joblib"
needs_raw = pytest.mark.skipif(not (RAW / "test.jsonl").exists(), reason="raw data not downloaded")
needs_model = pytest.mark.skipif(not BASE_MODEL.exists(), reason="notebook 04 not run")

MISSIONS = load_missions()


def first_mission() -> dict:
    return next(iter(MISSIONS.values()))


# ---------------------------------------------------------------- 1. honest missions
def test_1_missions_exist():
    assert len(MISSIONS) >= 5
    for m in MISSIONS.values():
        assert len(m["plan"]) >= 3 and m["task"]


@needs_raw
def test_1_missions_are_held_out_and_clean():
    test = {json.loads(line)["task_id"]: json.loads(line) for line in (RAW / "test.jsonl").open(encoding="utf-8")}
    train_ids = {json.loads(line)["task_id"] for line in (RAW / "train.jsonl").open(encoding="utf-8")}
    for mid in [k for k, m in MISSIONS.items() if not m["extended"]]:
        assert mid in test and mid not in train_ids
        assert test[mid]["failure_category"] is None


# ---------------------------------------------------------------- 2. faithful sandbox
def test_2_sandbox_rules():
    m = first_mission()
    tool0 = m["plan"][0]["tool_call"]
    sb = Sandbox(m)
    assert sb.call(tool0["name"], tool0["arguments"]) == m["plan"][0]["tool_output"]
    args = dict(tool0["arguments"]); missing = list(args)[0]; args.pop(missing)
    assert sb.call(tool0["name"], args) == {"status": "error", "error": f"missing_required_argument:{missing}"}
    assert sb.call("not_a_tool", {})["status"] == "error"
    sb.permitted.discard(tool0["name"])
    assert sb.call(tool0["name"], tool0["arguments"])["error"] == "permission_denied"
    assert len(sb.steps) == 4 and [s["step_index"] for s in sb.steps] == [0, 1, 2, 3]


def test_2_fault_fails_once_then_succeeds():
    m = first_mission()
    step = next(p for p in m["plan"] if p["tool_call"]["name"] == fault_tool(m))
    sb = Sandbox(m, inject_fault=True)
    assert sb.call(step["tool_call"]["name"], step["tool_call"]["arguments"]) == {"status": "error", "error": TRANSIENT}
    assert sb.call(step["tool_call"]["name"], step["tool_call"]["arguments"])["status"] == "success"


# ---------------------------------------------------------------- 3. scripted behaviors
def names(trace):
    return [s["tool_call"]["name"] for s in trace["agent_trajectory"]]


def statuses(trace):
    return [s["tool_output"]["status"] for s in trace["agent_trajectory"]]


@pytest.mark.parametrize("mid", list(MISSIONS))
def test_3_simulated_behaviors(mid):
    m = MISSIONS[mid]
    plan = [p["tool_call"]["name"] for p in m["plan"]]
    atlas = simulated_trace("atlas", m)
    assert names(atlas) == plan and set(statuses(atlas)) == {"success"}
    assert names(simulated_trace("flash", m)) == plan[:-1]
    echo = simulated_trace("echo", m)
    assert names(echo) == plan + [plan[1]]
    assert echo["agent_trajectory"][-1]["tool_call"] == echo["agent_trajectory"][1]["tool_call"]
    brittle = simulated_trace("brittle", m)
    assert names(brittle) == plan and statuses(brittle)[1] == "error"            # no retry
    sloppy = simulated_trace("sloppy", m)
    assert names(sloppy) == plan[:2] and statuses(sloppy)[-1] == "error"
    assert sloppy["agent_trajectory"][-1]["tool_output"]["error"].startswith("missing_required_argument")
    recover = simulated_trace("atlas", m, inject_fault=True)
    assert statuses(recover)[1:3] == ["error", "success"] and names(recover)[1] == names(recover)[2]
    # the model must never receive anything the strict view would not show
    assert all(set(t) <= {"task_description", "user_constraints", "initial_environment_state", "available_tools",
                          "tool_schemas", "tool_permissions", "agent_trajectory", "final_answer"}
               for t in (atlas, echo, brittle, sloppy))


# ---------------------------------------------------------------- 4. supervisor checks
def kinds(report):
    return {f["kind"] for f in report["findings"]}


@pytest.mark.parametrize("mid", list(MISSIONS))
def test_4_supervisor_checks(mid):
    from analysis import supervisor_checks
    m = MISSIONS[mid]
    check = lambda agent, fault=False: supervisor_checks(simulated_trace(agent, m, fault), m["plan"])  # noqa: E731
    assert kinds(check("atlas")) == set()
    assert kinds(check("flash")) == {"plan_incomplete"}
    assert kinds(check("echo")) == {"repeat"}
    assert kinds(check("brittle")) == {"error_not_recovered", "plan_incomplete"}
    assert {"missing_argument", "error_not_recovered", "plan_incomplete"} <= kinds(check("sloppy"))
    rec = check("atlas", True)
    assert kinds(rec) == set()
    assert any(f["kind"] == "error_recovered" for s in rec["steps"] for f in s["flags"])


@needs_model
def test_4_analysis_report():
    from agent_mirror.predict import AgentMirror
    from analysis import analyze
    model = AgentMirror(load_encoder=False)
    m = first_mission()
    r = analyze(model, simulated_trace("echo", m), m["plan"], ["duplicate_action"])
    for key in ("diagnosis", "recommendation", "checks", "agreement", "expectation", "model_input"):
        assert key in r
    assert 0 <= r["diagnosis"]["confidence"] <= 1 and len(r["diagnosis"]["top"]) == 5
    assert r["expectation"]["match"] == (r["diagnosis"]["prediction"] == "duplicate_action")
    rec = analyze(model, simulated_trace("atlas", m, True), m["plan"])
    if rec["diagnosis"]["prediction"] == "failure_to_recover":           # known model limit -> explicit caveat
        assert rec["caveat"] and not rec["agreement"]["agree"]


# ---------------------------------------------------------------- 5. benchmark file
@needs_raw
@needs_model
def test_5_benchmark_matches_recomputation():
    from agent_mirror.predict import AgentMirror
    from agents import mission_from_record
    bench = load_benchmark()
    model = AgentMirror(load_encoder=False)
    rows = [json.loads(line) for line in (RAW / "test.jsonl").open(encoding="utf-8")]
    missions = [mission_from_record(r) for r in rows if r["failure_category"] is None]
    assert bench["n_missions"] == len(missions)
    for agent in SIMULATED_AGENTS:
        preds = collections.Counter(model.baseline.predict(*model.inputs(simulated_trace(agent["id"], m)))["prediction"]
                                    for m in missions)
        assert dict(preds) == bench["agents"][agent["id"]]["predictions"], agent["id"]


# ---------------------------------------------------------------- 6. Claude loop (fake client)
class FakeClient:
    """Plays a scripted conversation: a call that hits the injected fault, a retry, the rest, then a summary."""

    def __init__(self, mission):
        self.calls = []
        plan = mission["plan"]
        seq = [plan[0], plan[1], plan[1]] + plan[2:]
        self.replies = [self._tool(i, p["tool_call"]) for i, p in enumerate(seq)]
        self.replies.append(SimpleNamespace(stop_reason="end_turn", content=[
            SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text="Done: all steps completed.")]))
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self.create))

    @staticmethod
    def _tool(i, call):
        return SimpleNamespace(stop_reason="tool_use", content=[
            SimpleNamespace(type="thinking", thinking=f"progress note {i}"),
            SimpleNamespace(type="tool_use", id=f"tu_{i}", name=call["name"], input=dict(call["arguments"]))])

    def create(self, **kw):
        self.calls.append(kw)
        return self.replies[len(self.calls) - 1]


def test_6_claude_loop_with_fake_client():
    m = first_mission()
    client = FakeClient(m)
    events = list(run_claude(m, inject_fault=True, client=client))
    trace = events[-1]["trace"]
    assert events[-1]["type"] == "done"
    assert statuses(trace)[:3] == ["success", "error", "success"]
    assert trace["final_answer"] == "Done: all steps completed."
    assert [e["type"] for e in events].count("step") == len(trace["agent_trajectory"])
    assert any(e["type"] == "thought" and e["text"] == "progress note 0" for e in events)
    first = client.calls[0]
    assert first["model"] and first["fallbacks"] == "default" and "tool_choice" not in first
    assert {t["name"] for t in first["tools"]} == set(m["environment"]["available_tools"])
    # the error is sent back to the model as an error tool_result
    sent = [b for msg in client.calls[-1]["messages"] if msg["role"] == "user" and isinstance(msg["content"], list)
            for b in msg["content"]]
    failed = next(b for b in sent if b["tool_use_id"] == "tu_1")
    assert failed["is_error"] is True and TRANSIENT in failed["content"]
    assert next(b for b in sent if b["tool_use_id"] == "tu_2")["is_error"] is False


def test_6_claude_refusal_stops_cleanly():
    m = first_mission()
    client = FakeClient(m)
    client.replies = [SimpleNamespace(stop_reason="refusal", content=[])]
    events = list(run_claude(m, client=client))
    assert events[0]["type"] == "error" and events[-1]["type"] == "done"
    assert events[-1]["trace"]["agent_trajectory"] == []


# ---------------------------------------------------------------- 7. HTTP stream
@needs_model
def test_7_http_run_stream():
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    import server

    server.STEP_DELAY = 0
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def request(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        c.request(method, path, body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    try:
        for page in ("/", "/live.js", "/live.css", "/lab.html", "/app.js"):
            assert request("GET", page)[0] == 200, page
        status, body = request("GET", "/api/agents")
        agents = json.loads(body)
        assert status == 200 and {a["id"] for a in agents} >= {"atlas", "flash", "echo", "brittle", "sloppy", "claude"}
        status, body = request("GET", "/api/missions")
        missions = json.loads(body)["missions"]
        assert status == 200 and len(missions) == len(MISSIONS)

        status, body = request("POST", "/api/run", json.dumps({"agent": "echo", "mission": missions[0]["id"]}))
        events = [json.loads(line) for line in body.decode("utf-8").splitlines() if line.strip()]
        assert status == 200 and events[0]["type"] == "start" and events[-1]["type"] == "analysis"
        n_steps = sum(e["type"] == "step" for e in events)
        assert n_steps == len(events[-1]["trace"]["agent_trajectory"]) == missions[0]["n_plan"] + 1
        assert request("POST", "/api/run", json.dumps({"agent": "nobody", "mission": missions[0]["id"]}))[0] == 400
        assert request("POST", "/api/run", json.dumps({"agent": "atlas", "mission": "nope"}))[0] == 400
    finally:
        httpd.shutdown()


# ---------------------------------------------------------------- 8. local agents (Ollama, fake client)
class FakeOllama:
    """Plays a local model: one call per turn (arguments sometimes sent as a JSON string), then an answer."""

    def __init__(self, mission, skip_last=True):
        plan = mission["plan"][:-1] if skip_last else mission["plan"]
        self.turns = [{"message": {"content": "", "tool_calls": [{"function": {
            "name": p["tool_call"]["name"],
            "arguments": json.dumps(p["tool_call"]["arguments"]) if i % 2 else p["tool_call"]["arguments"]}}]}}
            for i, p in enumerate(plan)]
        self.turns.append({"message": {"content": "All done.", "tool_calls": None}})
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        return self.turns[len(self.calls) - 1]


def test_8_ollama_loop_with_fake_client():
    from agents import run_ollama
    m = first_mission()
    client = FakeOllama(m)
    events = list(run_ollama("llama3.2:latest", m, client=client))
    trace = events[-1]["trace"]
    assert [s["tool_call"]["name"] for s in trace["agent_trajectory"]] == [p["tool_call"]["name"] for p in m["plan"][:-1]]
    assert set(statuses(trace)) == {"success"}                       # string arguments parsed correctly
    assert trace["final_answer"] == "All done."
    first = client.calls[0]
    assert first["model"] == "llama3.2:latest" and first["options"]["temperature"] == 0
    assert {t["function"]["name"] for t in first["tools"]} == set(m["environment"]["available_tools"])
    assert any(msg["role"] == "tool" for msg in client.calls[-1]["messages"])


def test_8_catalogue_has_real_and_test_agents():
    from agents import agents_catalogue
    cat = agents_catalogue()
    assert any(a["id"] == "claude" for a in cat)
    assert {a["id"] for a in cat if a["kind"] == "simulated"} == {"atlas", "flash", "echo", "brittle", "sloppy"}
    for a in cat:
        assert a["available"] or a["unavailable_reason"]


# ---------------------------------------------------------------- 9. long missions, protocols, designs
def test_9_long_missions():
    ext = [m for m in MISSIONS.values() if m["extended"]]
    assert len(ext) >= 5 and all(len(m["plan"]) >= 6 for m in ext)
    assert any(set(m["environment"]["available_tools"]) - set(m["environment"]["tool_permissions"]) for m in ext)
    for m in ext:                                   # the reference plan itself is valid in the sandbox
        sb = Sandbox(m)
        for p in m["plan"]:
            assert sb.call(p["tool_call"]["name"], p["tool_call"]["arguments"]) == p["tool_output"]


def test_9_sandbox_matches_arguments():
    m = MISSIONS["EXT_two_shipments"]
    sb = Sandbox(m)
    second = m["plan"][4]["tool_call"]
    assert sb.call(second["name"], second["arguments"]) == m["plan"][4]["tool_output"]
    from analysis import supervisor_checks
    trace = simulated_trace("flash", m)                           # forgets the second update_eta only
    cov = supervisor_checks(trace, m["plan"])["coverage"]
    assert cov["matched"] == [True] * 7 + [False]


class FakeJsonModel:
    """A model without native tools: answers JSON actions (one invalid line is tolerated as the end)."""

    def __init__(self, mission, plan_text=None):
        self.plan_text = plan_text
        self.actions = [json.dumps({"thought": f"step {i}", "tool": p["tool_call"]["name"],
                                    "arguments": p["tool_call"]["arguments"]}) for i, p in enumerate(mission["plan"])]
        self.actions.append(json.dumps({"thought": "done", "final_answer": "Finished."}))
        self.calls = []

    def chat(self, **kw):
        self.calls.append(kw)
        if "format" not in kw:                                    # plan request (plain text)
            return {"message": {"content": self.plan_text or "1. do everything"}}
        n = sum("format" in c for c in self.calls) - 1
        return {"message": {"content": self.actions[min(n, len(self.actions) - 1)]}}


@pytest.mark.parametrize("design", ["direct", "plan", "reflect"])
def test_9_json_protocol_and_designs(design):
    from agents import run_ollama
    m = MISSIONS["EXT_onboarding"]
    client = FakeJsonModel(m)
    events = list(run_ollama("codellama:7b", m, client=client, design=design, protocol="json"))
    trace = events[-1]["trace"]
    assert [s["tool_call"]["name"] for s in trace["agent_trajectory"]] == [p["tool_call"]["name"] for p in m["plan"]]
    assert set(statuses(trace)) == {"success"} and trace["final_answer"] == "Finished."
    thoughts = [e["text"] for e in events if e["type"] == "thought"]
    assert ("My plan:\n1. do everything" in thoughts) == (design == "plan")
    assert any("check my work" in t for t in thoughts) == (design == "reflect")
    assert "Available tools" in client.calls[-1]["messages"][0]["content"]       # tools described in the prompt


def test_9_wrong_values_are_flagged():
    """Replay of a real Llama 3.2 run: refunded 200 instead of 149.9, emailed customer 'get_customer'."""
    from analysis import supervisor_checks
    m = MISSIONS["EXT_refund_support"]
    sb = Sandbox(m)
    for name, args in [("get_order", {"order_id": "ORD_z7x5c3v1"}),
                       ("check_refund_policy", {"amount": 200, "order_id": "ORD_z7x5c3v1"}),
                       ("get_customer", {"customer_name": "Maria Lopez"}),
                       ("issue_refund", {"amount": 200, "order_id": "ORD_z7x5c3v1"}),
                       ("send_email", {"customer_id": "get_customer", "message": "Refund processed"}),
                       ("close_ticket", {"resolution": "Refund processed successfully", "ticket_id": "TCK_q8w2e4r6"})]:
        sb.call(name, args)
    findings = supervisor_checks(sb.trace(), m["plan"])["findings"]
    wrong = {f["step"]: f["text"] for f in findings if f["kind"] == "wrong_value"}
    assert set(wrong) == {1, 3, 4} and "expected 149.9" in wrong[3] and "get_customer" in wrong[4]
    assert any(f["kind"] == "plan_incomplete" and "get_ticket" in f["text"] for f in findings)
    # free-text arguments (message, resolution) are never compared
    assert all("message" not in t and "resolution" not in t for t in wrong.values())
