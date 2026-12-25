"""Turn an agent trace into the input text of the models.

Three *views* are defined. They differ only in the fields that can reveal the
label (finding of the EDA, notebook 02):

| view     | thoughts (`thought`) | tool error messages          | `final_answer` |
|----------|----------------------|------------------------------|----------------|
| leaky    | yes                  | yes                          | yes            |
| errors   | no                   | yes                          | no             |
| strict   | no                   | no (only `status=error`)     | no             |

Why: AgentFailureBench is generated procedurally. Each category has a fixed
`final_answer`, a dedicated error code (e.g. `permission_denied` <->
`unsafe_or_unauthorized_action`) and sometimes an injected thought ("Repeating an
already-successful call unnecessarily"). A model could then read the label
instead of reasoning about the trace. The `strict` view is the main protocol:
the model only sees what a supervisor would see without these hints, i.e. the
instruction, the constraints, the initial state, the tools and the sequence of
calls with their arguments and outputs.

Random identifiers (e.g. `SHP_tq9pajx9`) are replaced by `SHP#1`, `SHP#2`...
in order of appearance: the vocabulary noise disappears, but a model can still
see that an identifier is reused or was never returned by a tool.
"""
from __future__ import annotations

import json
import re
from typing import Any, Mapping

VIEWS = ("leaky", "errors", "strict")

# Upper-case prefix + random lower-case/digit suffix, e.g. SHP_tq9pajx9, INV_3a2047192939
_ID_RE = re.compile(r"\b([A-Z]{2,6})_([a-z0-9]{6,16})(?![a-z0-9])")


def _fmt_value(v: Any) -> str:
    if isinstance(v, str):
        return v
    return json.dumps(v, ensure_ascii=False, separators=(",", ":"))


def _fmt_kv(d: Mapping | None) -> str:
    if not d:
        return ""
    return ", ".join(f"{k}={_fmt_value(v)}" for k, v in d.items())


def anonymize_ids(text: str) -> str:
    """SHP_tq9pajx9 -> SHP#1 (numbered per prefix, in order of appearance)."""
    mapping: dict[str, str] = {}
    counters: dict[str, int] = {}

    def repl(m: re.Match) -> str:
        full, prefix = m.group(0), m.group(1)
        if full not in mapping:
            counters[prefix] = counters.get(prefix, 0) + 1
            mapping[full] = f"{prefix}#{counters[prefix]}"
        return mapping[full]

    return _ID_RE.sub(repl, text)


def _as_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    try:  # numpy array coming from pandas/parquet
        return list(x)
    except TypeError:
        return [x]


def render(record: Mapping[str, Any], view: str = "strict", anonymize: bool = True) -> str:
    """Render an AgentFailureBench record (or a trace typed in the demo) as text."""
    if view not in VIEWS:
        raise ValueError(f"unknown view {view!r}, expected {VIEWS}")

    lines = [f"TASK: {record.get('task_description') or ''}"]

    constraints = _as_list(record.get("user_constraints"))
    if constraints:
        lines.append("CONSTRAINTS: " + " | ".join(map(str, constraints)))

    state = record.get("initial_environment_state") or {}
    entities = state.get("domain_entities", state) if isinstance(state, Mapping) else {}
    if entities:
        lines.append("STATE: " + _fmt_kv(entities))

    schemas = record.get("tool_schemas") or {}
    tools = _as_list(record.get("available_tools")) or list(schemas)
    if tools:
        sig = [f"{t}({', '.join((schemas.get(t) or {}).keys())})" for t in tools]
        lines.append("TOOLS: " + " ; ".join(sig))
    perms = _as_list(record.get("tool_permissions"))
    if perms and set(perms) != set(tools):
        lines.append("PERMITTED: " + ", ".join(perms))

    steps = _as_list(record.get("agent_trajectory"))
    for i, step in enumerate(steps):
        step = step or {}
        call = step.get("tool_call") or {}
        out = dict(step.get("tool_output") or {})
        status = out.pop("status", "unknown")
        err = out.pop("error", None)

        if view == "leaky" and step.get("thought"):
            lines.append(f"[STEP {i}] THOUGHT: {step['thought']}")
        line = f"[STEP {i}] CALL {call.get('name', '?')}({_fmt_kv(call.get('arguments'))}) -> {status}"
        if status == "error":
            if view != "strict" and err:
                line += f" ({err})"
        if out:
            line += " | " + _fmt_kv(out)
        lines.append(line)

    lines.append(f"[END] {len(steps)} step(s)")
    if view == "leaky" and record.get("final_answer"):
        lines.append(f"FINAL ANSWER: {record['final_answer']}")

    text = "\n".join(lines)
    return anonymize_ids(text) if anonymize else text


def add_text_columns(df, views=VIEWS):
    """Add a `text_<view>` column for each view (used by the notebooks and training)."""
    records = df.to_dict("records")
    for v in views:
        df[f"text_{v}"] = [render(r, v) for r in records]
    return df
