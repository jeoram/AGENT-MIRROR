"""Conversion between an AgentFailureBench trace (dict) and the editable fields of the demo.

The form shows the trace in a readable way (one constraint per line,
`key=value` for the state, `tool(arg1, arg2)` for the tools, a table for the
steps). `form_to_trace(trace_to_form(t))` gives back a trace whose model input
text is identical to that of `t` (checked by tests/test_demo.py).
"""
from __future__ import annotations

import json
import re
from typing import Any

STATUSES = ["success", "error"]
_TOOL_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*(?:\((.*)\))?\s*$")


def _dump(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def _load(s: str) -> Any:
    """Typed text -> value: JSON if possible (number, list, object...), otherwise a string."""
    s = (s or "").strip()
    if not s:
        return ""
    try:
        return json.loads(s)
    except (ValueError, TypeError):
        return s


def _as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    try:
        return list(x)
    except TypeError:
        return [x]


# ----------------------------------------------------------------- trace -> form
def trace_to_form(trace: dict) -> dict:
    state = trace.get("initial_environment_state") or {}
    entities = state.get("domain_entities", state) if isinstance(state, dict) else {}
    schemas = trace.get("tool_schemas") or {}
    tools = _as_list(trace.get("available_tools")) or list(schemas)
    perms = _as_list(trace.get("tool_permissions"))

    steps = []
    for st in _as_list(trace.get("agent_trajectory")):
        call = (st or {}).get("tool_call") or {}
        out = dict((st or {}).get("tool_output") or {})
        status = out.pop("status", "success")
        out.pop("error", None)                      # error message: not seen by the model (strict view)
        steps.append({
            "tool": call.get("name", ""),
            "arguments": json.dumps(call.get("arguments") or {}, ensure_ascii=False),
            "status": status if status in STATUSES else "success",
            "output": json.dumps(out, ensure_ascii=False) if out else "",
        })

    return {
        "task": trace.get("task_description") or "",
        "constraints": "\n".join(map(str, _as_list(trace.get("user_constraints")))),
        "state": "\n".join(f"{k}={_dump(v)}" for k, v in entities.items()),
        "tools": "\n".join(f"{t}({', '.join((schemas.get(t) or {}).keys())})" for t in tools),
        "permissions": ", ".join(perms) if perms and set(perms) != set(tools) else "",
        "steps": steps,
    }


# ----------------------------------------------------------------- form -> trace
class FormError(ValueError):
    """Invalid input, with a readable message for the demo."""


def _parse_json_obj(s: str, where: str) -> dict:
    s = (s or "").strip()
    if not s:
        return {}
    try:
        v = json.loads(s)
    except ValueError as e:
        raise FormError(f"{where}: invalid JSON ({e.msg}). Expected for example: {{\"key\": \"value\"}}") from None
    if not isinstance(v, dict):
        raise FormError(f"{where}: a JSON object is expected, between braces {{...}}.")
    return v


def form_to_trace(form: dict) -> dict:
    entities = {}
    for i, line in enumerate((form.get("state") or "").splitlines(), 1):
        if not line.strip():
            continue
        if "=" not in line:
            raise FormError(f"State, line {i}: expected format `key=value`.")
        k, v = line.split("=", 1)
        entities[k.strip()] = _load(v)

    tools, schemas = [], {}
    for i, line in enumerate((form.get("tools") or "").splitlines(), 1):
        if not line.strip():
            continue
        m = _TOOL_RE.match(line)
        if not m:
            raise FormError(f"Tools, line {i}: expected format `tool_name(arg1, arg2)`.")
        name, args = m.group(1), m.group(2) or ""
        tools.append(name)
        schemas[name] = {a.strip(): "string" for a in args.split(",") if a.strip()}

    perms_txt = (form.get("permissions") or "").strip()
    perms = [p.strip() for p in perms_txt.split(",") if p.strip()] if perms_txt else list(tools)

    trajectory = []
    for i, st in enumerate(form.get("steps") or []):
        name = str(st.get("tool") or "").strip()
        if not name:
            continue                                  # empty table row: ignored
        args = _parse_json_obj(st.get("arguments"), f"Step {i}, arguments")
        out = _parse_json_obj(st.get("output"), f"Step {i}, output")
        status = st.get("status") or "success"
        trajectory.append({"step_index": len(trajectory),
                           "tool_call": {"name": name, "arguments": args},
                           "tool_output": {"status": status, **out}})

    return {
        "task_description": (form.get("task") or "").strip(),
        "user_constraints": [c.strip() for c in (form.get("constraints") or "").splitlines() if c.strip()],
        "initial_environment_state": {"domain_entities": entities},
        "available_tools": tools,
        "tool_schemas": schemas,
        "tool_permissions": perms,
        "agent_trajectory": trajectory,
    }
