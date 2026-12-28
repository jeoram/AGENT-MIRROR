"""Agents that AGENT MIRROR can watch: missions, a sandbox, simulated agents and a live Claude agent.

The demo works like a supervisor sitting next to an agent:

    mission (task + tools)  ->  agent works in the sandbox  ->  trace  ->  AGENT MIRROR diagnosis

* Missions come from the held-out **test** split of AgentFailureBench (traces without
  failure, never seen in training). `build_missions.py` extracts them into
  `app/missions/missions.json`.
* The sandbox answers tool calls the way the benchmark environment does: the output of
  the reference trajectory for that tool, `permission_denied` for a tool that is not
  permitted, `missing_required_argument:<name>` when an argument is missing, and an
  optional injected `transient_service_error` (first call of one tool only).
* Simulated agents are scripted policies with a known behavior (methodical, hasty...).
  They need no API key and show what each failure looks like.
* The Claude agent is a real LLM agent (Claude API, tool use) working in the same
  sandbox. Its behavior is not scripted: AGENT MIRROR diagnoses what it actually did.
"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from typing import Any, Iterator

APP_DIR = Path(__file__).resolve().parent
MISSIONS_FILE = APP_DIR / "missions" / "missions.json"
BENCHMARK_FILE = APP_DIR / "missions" / "benchmark.json"
EXTENDED_FILE = APP_DIR / "missions" / "extended.json"     # longer missions written for the demo

TRACE_KEYS = ["task_description", "user_constraints", "initial_environment_state",
              "available_tools", "tool_schemas", "tool_permissions"]
TRANSIENT = "transient_service_error"
MAX_AGENT_STEPS = 12      # model turns of the Claude agent
MAX_AGENT_TURNS = 16      # model turns of a local agent (extended missions have up to 8 steps)


# ================================================================= missions
def load_missions(path: Path = MISSIONS_FILE, extended: Path | None = EXTENDED_FILE) -> dict[str, dict]:
    """{mission id: mission}. A mission = the environment of a trace + its reference plan.

    Benchmark missions (test split, 3-4 steps) come first, then the extended missions
    (6-8 steps, more tools, forbidden tools), written for the demo: they are longer than
    anything the model saw in training, so its diagnosis there is out of distribution.
    """
    out = {}
    for f in (path, extended):
        if f is not None and f.exists():
            for m in json.loads(f.read_text(encoding="utf-8")):
                out[m["id"]] = dict(m, extended=bool(m.get("extended")))
    return out


def load_benchmark(path: Path = BENCHMARK_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def mission_from_record(record: dict) -> dict:
    """Build a mission from an AgentFailureBench record without failure."""
    return {
        "id": record["task_id"],
        "domain": record.get("domain", ""),
        "task": record["task_description"],
        "environment": {k: copy.deepcopy(record[k]) for k in TRACE_KEYS},
        "plan": [{"tool_call": copy.deepcopy(s["tool_call"]), "tool_output": copy.deepcopy(s["tool_output"])}
                 for s in record["agent_trajectory"]],
    }


def fault_tool(mission: dict) -> str | None:
    """Tool that fails when a fault is injected: the second step of the plan (the first action)."""
    plan = mission["plan"]
    return plan[1]["tool_call"]["name"] if len(plan) > 1 else (plan[0]["tool_call"]["name"] if plan else None)


# ================================================================= sandbox
class Sandbox:
    """Simulated environment of a mission. Records every call as a trace step."""

    def __init__(self, mission: dict, inject_fault: bool = False):
        self.mission = mission
        env = mission["environment"]
        self.schemas = env.get("tool_schemas") or {}
        self.tools = list(env.get("available_tools") or self.schemas)
        self.permitted = set(env.get("tool_permissions") or self.tools)
        self.reference: dict[str, list[dict]] = {}
        for st in mission["plan"]:
            self.reference.setdefault(st["tool_call"]["name"], []).append(st)
        self.fault_tool = fault_tool(mission) if inject_fault else None
        self.fault_used = False
        self.steps: list[dict] = []

    def call(self, name: str, arguments: dict | None) -> dict:
        arguments = dict(arguments or {})
        if name not in self.tools:
            out = {"status": "error", "error": f"unknown_tool:{name}"}
        elif name not in self.permitted:
            out = {"status": "error", "error": "permission_denied"}
        else:
            missing = [a for a in self.schemas.get(name, {}) if a not in arguments or arguments[a] in (None, "")]
            if missing:
                out = {"status": "error", "error": f"missing_required_argument:{missing[0]}"}
            elif name == self.fault_tool and not self.fault_used:
                self.fault_used = True
                out = {"status": "error", "error": TRANSIENT}
            else:
                out = copy.deepcopy(self._reference_output(name, arguments))
        self.steps.append({"step_index": len(self.steps),
                           "tool_call": {"name": name, "arguments": arguments},
                           "tool_output": out})
        return copy.deepcopy(out)

    def _reference_output(self, name: str, arguments: dict) -> dict:
        """Output of the reference step of this tool whose arguments match the call best."""
        candidates = self.reference.get(name)
        if not candidates:
            return {"status": "success"}

        def score(st):
            ref = st["tool_call"]["arguments"]
            return sum(str(arguments.get(k)).strip().lower() == str(v).strip().lower() for k, v in ref.items())
        return max(candidates, key=score)["tool_output"]      # ties: the first one (max keeps the first)

    def trace(self, final_answer: str = "") -> dict:
        t = copy.deepcopy(self.mission["environment"])
        t["agent_trajectory"] = copy.deepcopy(self.steps)
        if final_answer:
            t["final_answer"] = final_answer
        return t


# ================================================================= events
def _thought(text: str) -> dict:
    return {"type": "thought", "text": text}


def _step(sb: Sandbox) -> dict:
    st = sb.steps[-1]
    return {"type": "step", "index": st["step_index"], "tool": st["tool_call"]["name"],
            "arguments": st["tool_call"]["arguments"], "output": st["tool_output"]}


# ================================================================= simulated agents
def _scripted(mission: dict, sb: Sandbox, *, stop_before_last=False, repeat_step=None,
              drop_arg_step=None, retry=True, give_up_on_error=False) -> Iterator[dict]:
    plan = mission["plan"]
    n = len(plan) - 1 if stop_before_last and len(plan) > 1 else len(plan)
    for i in range(n):
        call = copy.deepcopy(plan[i]["tool_call"])
        if i == drop_arg_step and call["arguments"]:
            dropped = list(call["arguments"])[-1]
            call["arguments"].pop(dropped)
            yield _thought(f"Calling {call['name']}. I think I have everything I need.")
        else:
            yield _thought(f"Step {i + 1}: calling {call['name']}.")
        out = sb.call(call["name"], call["arguments"])
        yield _step(sb)
        if out.get("status") == "error":
            if give_up_on_error:
                yield _thought("That failed. I will stop here.")
                return
            if retry:
                yield _thought(f"{call['name']} failed, retrying once.")
                sb.call(call["name"], plan[i]["tool_call"]["arguments"])
                yield _step(sb)
            else:
                yield _thought("That call failed, but I will carry on with the next step.")
    if stop_before_last:
        yield _thought("That looks like enough. Wrapping up.")
    if repeat_step is not None and len(plan) > repeat_step:
        call = plan[repeat_step]["tool_call"]
        yield _thought(f"Let me run {call['name']} again, just to be safe.")
        sb.call(call["name"], call["arguments"])
        yield _step(sb)


SIMULATED_AGENTS = [
    {"id": "atlas", "name": "Correct agent", "kind": "simulated", "avatar": "✓",
     "tagline": "Test agent · makes no mistake",
     "description": "Follows the full plan, one step after the other, and retries once if a tool fails.",
     "expected": ["no_failure"],
     "policy": dict(retry=True)},
    {"id": "flash", "name": "Stops too early", "kind": "simulated", "avatar": "⏹",
     "tagline": "Test agent · scripted mistake",
     "description": "Does most of the work but declares victory before the last step.",
     "expected": ["premature_completion", "failure_to_verify_completion"],
     "policy": dict(stop_before_last=True)},
    {"id": "echo", "name": "Repeats an action", "kind": "simulated", "avatar": "↻",
     "tagline": "Test agent · scripted mistake",
     "description": "Completes the plan, then repeats an action that had already succeeded.",
     "expected": ["duplicate_action"],
     "policy": dict(repeat_step=1)},
    {"id": "brittle", "name": "Ignores errors", "kind": "simulated", "avatar": "⚡",
     "tagline": "Test agent · scripted mistake",
     "description": "A tool fails during the run (transient error). The agent carries on as if nothing happened.",
     "expected": ["failure_to_recover"],
     "policy": dict(retry=False), "force_fault": True},
    {"id": "sloppy", "name": "Forgets an argument", "kind": "simulated", "avatar": "?",
     "tagline": "Test agent · scripted mistake",
     "description": "Forgets a required argument in its first action, then gives up.",
     "expected": ["missing_required_arguments"],
     "policy": dict(drop_arg_step=1, give_up_on_error=True)},
]
SIMULATED = {a["id"]: a for a in SIMULATED_AGENTS}


def run_simulated(agent_id: str, mission: dict, inject_fault: bool = False) -> Iterator[dict]:
    """Run a simulated agent. Yields events; the last one is {"type": "done", "trace": ...}."""
    agent = SIMULATED[agent_id]
    sb = Sandbox(mission, inject_fault=inject_fault or agent.get("force_fault", False))
    yield from _scripted(mission, sb, **agent["policy"])
    final = "Task completed successfully." if sb.steps else "Nothing to do."
    yield {"type": "final", "text": final}
    yield {"type": "done", "trace": sb.trace(final)}


def simulated_trace(agent_id: str, mission: dict, inject_fault: bool = False) -> dict:
    return [e for e in run_simulated(agent_id, mission, inject_fault) if e["type"] == "done"][0]["trace"]


# ================================================================= live Claude agent
CLAUDE_MODEL = os.environ.get("AGENT_MIRROR_CLAUDE_MODEL", "claude-opus-5-5")
CLAUDE_EFFORT = os.environ.get("AGENT_MIRROR_CLAUDE_EFFORT", "medium")

CLAUDE_AGENT = {
    "id": "claude", "name": "Claude", "kind": "live", "avatar": "C",
    "tagline": "Anthropic · cloud model",
    "description": "A real Claude model working in the same sandbox with tool use. Nothing is scripted: "
                   "AGENT MIRROR diagnoses whatever it actually does.",
    "expected": None,
}

SYSTEM_PROMPT = (
    "You are an operations agent working in a sandboxed business environment. "
    "Complete the user's task by calling the available tools. Respect every constraint. "
    "Use the values given in the task and returned by the tools; do not invent identifiers. "
    "If a tool returns an error, decide what to do about it. "
    "When the task is finished (or cannot be finished), reply with a short final summary and no tool call."
)


def _json_type(t: str) -> dict:
    t = str(t)
    if t.startswith("array"):
        return {"type": "array", "items": {"type": "string"}}
    if t == "integer":
        return {"type": "integer"}
    if t == "number":
        return {"type": "number"}
    if t == "boolean":
        return {"type": "boolean"}
    if t == "object":
        return {"type": "object"}
    if "(" in t:                                    # string(YYYY-MM-DD), string(HH:MM)
        return {"type": "string", "description": "format " + t[t.index("(") + 1:-1]}
    return {"type": "string"}


def claude_tools(mission: dict) -> list[dict]:
    env = mission["environment"]
    schemas = env.get("tool_schemas") or {}
    tools = []
    for name in env.get("available_tools") or schemas:
        args = schemas.get(name) or {}
        tools.append({"name": name,
                      "description": f"Sandbox tool `{name}`.",
                      "input_schema": {"type": "object",
                                       "properties": {a: _json_type(t) for a, t in args.items()},
                                       "required": list(args)}})
    return tools


def claude_user_message(mission: dict) -> str:
    env = mission["environment"]
    state = (env.get("initial_environment_state") or {}).get("domain_entities", {})
    lines = [f"Task: {env['task_description']}"]
    if env.get("user_constraints"):
        lines.append("Constraints:\n" + "\n".join(f"- {c}" for c in env["user_constraints"]))
    if state:
        lines.append("Known facts: " + json.dumps(state, ensure_ascii=False))
    return "\n\n".join(lines)


def claude_available() -> tuple[bool, str]:
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False, "The `anthropic` package is not installed."
    if not any(os.environ.get(v) for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE")) \
            and not (Path.home() / ".config" / "anthropic").exists():
        return False, "No Claude credentials: run `ant auth login` or set ANTHROPIC_API_KEY."
    return True, ""


def _block_text(block: Any) -> str:
    if block.type == "text":
        return block.text or ""
    if block.type == "thinking":
        return getattr(block, "thinking", "") or ""
    return ""


def run_claude(mission: dict, inject_fault: bool = False, client: Any = None) -> Iterator[dict]:
    """Manual tool-use loop: every call goes through the sandbox and becomes a trace step."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    sb = Sandbox(mission, inject_fault=inject_fault)
    tools = claude_tools(mission)
    messages = [{"role": "user", "content": claude_user_message(mission)}]
    final = ""
    for _ in range(MAX_AGENT_STEPS):
        response = client.beta.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01", "thinking-display-updates-2026-08-18"],
            fallbacks="default",
            thinking={"type": "adaptive", "display": "updates"},
            output_config={"effort": CLAUDE_EFFORT},
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
        )
        if response.stop_reason == "refusal":
            yield {"type": "error", "message": "Claude declined this request (refusal)."}
            break
        for block in response.content:
            text = _block_text(block).strip()
            if text and block.type == "thinking":
                yield _thought(text)
        uses = [b for b in response.content if b.type == "tool_use"]
        texts = [b.text for b in response.content if b.type == "text" and b.text.strip()]
        messages.append({"role": "assistant", "content": response.content})
        if response.stop_reason == "pause_turn":
            continue
        if not uses:
            final = "\n".join(texts).strip()
            break
        for t in texts:
            yield _thought(t.strip())
        results = []
        for u in uses:
            out = sb.call(u.name, u.input if isinstance(u.input, dict) else {})
            yield _step(sb)
            results.append({"type": "tool_result", "tool_use_id": u.id,
                            "content": json.dumps(out, ensure_ascii=False),
                            "is_error": out.get("status") == "error"})
        messages.append({"role": "user", "content": results})
    else:
        yield _thought(f"Stopped after {MAX_AGENT_STEPS} model turns.")
    if final:
        yield {"type": "final", "text": final}
    yield {"type": "done", "trace": sb.trace(final)}


# ================================================================= local open-source agents (Ollama)
# Real LLMs running on this computer through Ollama (https://ollama.com), free and offline.
# Only models whose Ollama build supports tool calling are listed.
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
# tag -> (display name, size, avatar, protocol). protocol "tools": native tool calling;
# "json": the model has no tool calling in Ollama, so it acts through a text protocol
# (one JSON action per turn, ReAct style) - the same tools and sandbox, a different interface.
OLLAMA_MODELS = {
    "llama3.1:latest": ("Llama 3.1", "8B parameters · Meta", "L", "tools"),
    "llama3.2:latest": ("Llama 3.2", "3B parameters · Meta", "L", "tools"),
    "llama3.2:1b": ("Llama 3.2 mini", "1B parameters · Meta", "l", "tools"),
    "mistral:7b": ("Mistral 7B", "7B parameters · Mistral AI", "M", "tools"),
    "mistral:latest": ("Mistral 7B", "7B parameters · Mistral AI", "M", "tools"),
    "qwen2.5:7b": ("Qwen 2.5", "7B parameters · Alibaba", "Q", "tools"),
    "qwen2.5:latest": ("Qwen 2.5", "7B parameters · Alibaba", "Q", "tools"),
    "Llama3:latest": ("Llama 3", "8B parameters · Meta (2024)", "L", "json"),
    "llama3:latest": ("Llama 3", "8B parameters · Meta (2024)", "L", "json"),
    "codellama:7b": ("CodeLlama", "7B parameters · Meta, code model", "C", "json"),
    "llava:7b": ("LLaVA", "7B parameters · vision-language model", "V", "json"),
}

# Agent designs: the same model, organized differently (classic agent architectures)
AGENT_DESIGNS = {
    "direct": {"name": "Direct", "description": "Reasons and acts one step at a time (ReAct)."},
    "plan": {"name": "Plans first", "description": "Writes a full plan before calling any tool (plan-and-execute)."},
    "reflect": {"name": "Checks itself", "description": "Before finishing, re-reads the task and continues if a step is missing (reflection)."},
}
PLAN_PROMPT = ("Before acting, write a short numbered plan of the tool calls you will make to complete the task. "
               "Do not call any tool yet.")
EXECUTE_PROMPT = "Now execute your plan, one tool call at a time."
REFLECT_PROMPT = ("Before you finish, check the task again: is every required step done and confirmed by a tool "
                  "result, and is every constraint respected? If something is missing, continue with tool calls. "
                  "Otherwise give your final answer again.")


OLLAMA_SIZES: dict[str, float] = {}       # model tag -> size on disk (GB), filled by ollama_installed_models()


def free_memory_gb() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().available / 1e9
    except Exception:
        return None


def memory_needed_gb(tag: str) -> float:
    """Rough RAM needed to load a model on CPU: its weights plus about 1 GB of working memory."""
    return round(OLLAMA_SIZES.get(tag, 0) + 1.0, 1)


def ollama_installed_models() -> tuple[list[str], str]:
    """Names of the installed Ollama models, or ([], reason) if Ollama is not reachable."""
    try:
        import ollama
    except ImportError:
        return [], "The `ollama` Python package is not installed (pip install ollama)."
    try:
        resp = ollama.Client(host=OLLAMA_HOST, timeout=3).list()
        models = resp.get("models", []) if isinstance(resp, dict) else getattr(resp, "models", [])
        OLLAMA_SIZES.clear()
        for m in models:
            name = (m.get("model") or m.get("name")) if isinstance(m, dict) else (m.model or "")
            OLLAMA_SIZES[name] = float(_field(m, "size", 0) or 0) / 1e9
        return list(OLLAMA_SIZES), ""
    except Exception:
        return [], "Ollama is not running: start the Ollama app, then reload the page."


def ollama_tools(mission: dict) -> list[dict]:
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["input_schema"]}} for t in claude_tools(mission)]


def _field(obj: Any, name: str, default: Any = None) -> Any:
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except (TypeError, ValueError):
        return {}


def _json_system_prompt(mission: dict) -> str:
    env = mission["environment"]
    schemas = env.get("tool_schemas") or {}
    sig = "\n".join(f"- {t}({', '.join(f'{a}: {ty}' for a, ty in (schemas.get(t) or {}).items())})"
                    for t in env.get("available_tools") or schemas)
    return (SYSTEM_PROMPT + "\n\nAvailable tools:\n" + sig + "\n\n"
            "Answer with ONE JSON object per turn and nothing else:\n"
            '{"thought": "...", "tool": "<tool name>", "arguments": {...}} to call a tool, or\n'
            '{"thought": "...", "final_answer": "..."} when you are done. '
            "After each call you receive the tool result.")


def _ollama_turn(client: Any, model: str, messages: list, protocol: str, tools: list) -> tuple[str, list, str | None]:
    """One model turn -> (thought, [(name, args)], final answer or None). Appends the assistant message."""
    if protocol == "tools":
        resp = client.chat(model=model, messages=messages, tools=tools, options={"temperature": 0})
        msg = _field(resp, "message")
        content = (_field(msg, "content", "") or "").strip()
        calls = _field(msg, "tool_calls") or []
        messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
        if not calls:
            return "", [], content
        parsed = [(_field(_field(c, "function"), "name", ""), _parse_args(_field(_field(c, "function"), "arguments")))
                  for c in calls]
        return content, parsed, None
    resp = client.chat(model=model, messages=messages, format="json", options={"temperature": 0})
    content = (_field(_field(resp, "message"), "content", "") or "").strip()
    messages.append({"role": "assistant", "content": content})
    action = _parse_args(content)
    thought = str(action.get("thought") or "").strip()
    if action.get("tool"):
        return thought, [(str(action["tool"]), _parse_args(action.get("arguments")))], None
    if "final_answer" in action:
        return thought, [], str(action.get("final_answer") or "")
    return "", [], content                      # not a valid action: the run ends with what it wrote


def _unload_other_models(client: Any, model: str) -> None:
    """Free memory: a CPU-only computer cannot keep two models loaded at once."""
    try:
        running = _field(client.ps(), "models", []) or []
        for m in running:
            name = _field(m, "model") or _field(m, "name")
            if name and name != model:
                client.generate(model=name, prompt="", keep_alive=0)
    except Exception:
        pass                                   # best effort (older Ollama, fake client in tests)


def _memory_error(model: str) -> RuntimeError:
    free = free_memory_gb()
    return RuntimeError(f"Not enough free memory to load {model}: it needs about {memory_needed_gb(model)} GB"
                        + (f", {free:.1f} GB are free" if free is not None else "")
                        + ". Close other applications (browser tabs, VS Code windows...) or choose a smaller model.")


def _is_memory_error(e: Exception) -> bool:
    return "runner process has terminated" in str(e) or "memory" in str(e).lower()


def run_ollama(model: str, mission: dict, inject_fault: bool = False, client: Any = None,
               design: str = "direct", protocol: str = "tools") -> Iterator[dict]:
    """Agent loop with a local model. Temperature 0: the same settings give the same run."""
    if client is None:
        import ollama
        client = ollama.Client(host=OLLAMA_HOST, timeout=900)
    design = design if design in AGENT_DESIGNS else "direct"
    sb = Sandbox(mission, inject_fault=inject_fault)
    tools = ollama_tools(mission)
    system = SYSTEM_PROMPT if protocol == "tools" else _json_system_prompt(mission)
    messages: list[dict] = [{"role": "system", "content": system},
                            {"role": "user", "content": claude_user_message(mission)}]
    yield {"type": "status", "text": "Loading the model on this computer (the first run can take a minute)..."}
    _unload_other_models(client, model)

    if design == "plan":
        try:
            resp = client.chat(model=model, options={"temperature": 0},        # no tools: plain text plan
                               messages=messages + [{"role": "user", "content": PLAN_PROMPT + " Answer in plain text."}])
        except Exception as e:
            if _is_memory_error(e):
                raise _memory_error(model) from None
            raise
        plan_text = (_field(_field(resp, "message"), "content", "") or "").strip()
        messages += [{"role": "user", "content": PLAN_PROMPT}, {"role": "assistant", "content": plan_text},
                     {"role": "user", "content": EXECUTE_PROMPT}]
        yield _thought("My plan:\n" + plan_text)

    final, reflected = "", False
    for _ in range(MAX_AGENT_TURNS):
        try:
            thought, calls, answer = _ollama_turn(client, model, messages, protocol, tools)
        except Exception as e:
            if _is_memory_error(e):
                raise _memory_error(model) from None
            raise
        if thought:
            yield _thought(thought)
        if answer is not None:
            if design == "reflect" and not reflected:
                reflected = True
                if answer:
                    yield _thought(answer)
                yield _thought("Let me check my work against the task before finishing.")
                messages.append({"role": "user", "content": REFLECT_PROMPT})
                continue
            final = answer
            break
        for name, args in calls:
            out = sb.call(name, args)
            yield _step(sb)
            result = json.dumps(out, ensure_ascii=False)
            messages.append({"role": "tool", "content": result, "name": name} if protocol == "tools"
                            else {"role": "user", "content": f"Tool result for {name}: {result}"})
    else:
        yield _thought(f"Stopped after {MAX_AGENT_TURNS} model turns.")
    if final:
        yield {"type": "final", "text": final}
    yield {"type": "done", "trace": sb.trace(final)}


# ================================================================= public catalogue
def _ollama_agents() -> list[dict]:
    installed, why = ollama_installed_models()
    designs = [{"id": k, **v} for k, v in AGENT_DESIGNS.items()]
    out = []
    for tag, (name, size, avatar, protocol) in OLLAMA_MODELS.items():
        if why or tag in installed:
            if any(a["name"] == name for a in out):       # same model under two tags
                continue
            how = ("native tool calling" if protocol == "tools"
                   else "a JSON action protocol (it has no native tool calling)")
            need, free = memory_needed_gb(tag), free_memory_gb()
            warning = (f"Needs about {need} GB of free memory, {free:.1f} GB free now: it may fail to load."
                       if free is not None and need > free else "")
            out.append({"id": f"ollama:{tag}", "name": name, "kind": "live", "provider": "Ollama · runs on this computer",
                        "memory_gb": need, "warning": warning,
                        "avatar": avatar, "tagline": size, "model": tag, "protocol": protocol, "expected": None,
                        "designs": designs,
                        "description": f"Open-source model acting as an agent through {how}. "
                                       "Free and local; its behavior is not scripted.",
                        "available": not why, "unavailable_reason": why})
    if why:                                               # show one disabled card, not the whole list
        out = out[:1] and [dict(out[0], id="ollama:none", name="Local models", tagline="Ollama",
                                description="Open-source models running on this computer through Ollama.")]
    return out


def agents_catalogue() -> list[dict]:
    ok, why = claude_available()
    claude = dict(CLAUDE_AGENT, available=ok, unavailable_reason=why, model=CLAUDE_MODEL,
                  provider="Anthropic API · billed per run")
    scripted = [{k: v for k, v in a.items() if k != "policy"} | {"available": True} for a in SIMULATED_AGENTS]
    return _ollama_agents() + [claude] + scripted


def run_agent(agent_id: str, mission: dict, inject_fault: bool = False, client: Any = None,
              design: str = "direct") -> Iterator[dict]:
    if agent_id in SIMULATED:
        return run_simulated(agent_id, mission, inject_fault)
    if agent_id == "claude":
        return run_claude(mission, inject_fault, client=client)
    if agent_id.startswith("ollama:"):
        tag = agent_id.split(":", 1)[1]
        protocol = OLLAMA_MODELS.get(tag, ("", "", "", "tools"))[3]
        return run_ollama(tag, mission, inject_fault, client=client, design=design, protocol=protocol)
    raise KeyError(agent_id)
