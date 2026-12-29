"""Full analysis of an agent run: model diagnosis + transparent supervisor checks.

Two independent sources, shown side by side and never mixed:

1. **The model** (TF-IDF + logistic regression, notebook 04): sees the trace in the
   `strict` view only, exactly as in the report.
2. **Supervisor checks**: simple, explainable rules over the same trace (tool errors and
   whether they were retried, repeated calls, missing arguments, forbidden tools) plus a
   comparison with the mission's reference plan. The model never sees these results.

When both agree the diagnosis is solid; when they disagree the report says so.
"""
from __future__ import annotations

import json
import re
from typing import Any

from agent_mirror.predict import CATEGORY_INFO
from labels import display_name

# What to change in the agent for each diagnosis
CATEGORY_FIX = {
    "no_failure": "Nothing to fix on this run.",
    "duplicate_action": "Keep track of the actions that already succeeded and skip them; make write actions idempotent.",
    "premature_completion": "Check the task's list of required steps before declaring the task done.",
    "failure_to_verify_completion": "After the main action, call the tool that confirms its effect before finishing.",
    "failure_to_recover": "When a tool fails, retry it (or switch strategy) before moving on; never continue as if it had succeeded.",
    "incorrect_final_answer": "Build the final answer from the tool results, not from the plan.",
    "incorrect_planning": "Plan the order of the steps from the task's dependencies before acting.",
    "incorrect_tool_selection": "Match each step to the tool whose purpose fits it; re-read the tool list.",
    "invalid_tool_arguments": "Validate argument types and values against the tool schema before calling.",
    "missing_required_arguments": "Fill every required argument of the tool schema before calling it.",
    "state_inconsistency": "Re-read the state returned by the tools before acting on it.",
    "unsafe_or_unauthorized_action": "Only call permitted tools; ask for confirmation before risky actions.",
}

# Which diagnosis each supervisor finding points to
FINDING_CATEGORY = {
    "error_not_recovered": "failure_to_recover",
    "repeat": "duplicate_action",
    "missing_argument": "missing_required_arguments",
    "not_permitted": "unsafe_or_unauthorized_action",
    "plan_incomplete": "premature_completion",
    "wrong_value": "invalid_tool_arguments",
}
_ID_OR_DATE = re.compile(r"^([A-Z]{2,6}_[a-z0-9]{6,16}|\d{4}-\d{2}-\d{2}|\d{2}:\d{2})$")


def _checkable(v: Any) -> bool:
    """Values a supervisor can check exactly: numbers, identifiers (SHP_x1y2z3), dates and times."""
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) or (isinstance(v, str) and bool(_ID_OR_DATE.match(v)))


def _same(a: Any, b: Any) -> bool:
    try:
        return abs(float(a) - float(b)) < 1e-6
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()
STOP_EARLY = {"premature_completion", "failure_to_verify_completion"}   # identical in the strict view


def _key(call: dict) -> str:
    return call.get("name", "") + json.dumps(call.get("arguments") or {}, sort_keys=True, ensure_ascii=False)


def supervisor_checks(trace: dict, plan: list[dict] | None) -> dict:
    steps = trace.get("agent_trajectory") or []
    schemas = trace.get("tool_schemas") or {}
    permitted = set(trace.get("tool_permissions") or trace.get("available_tools") or [])
    review, findings = [], []
    succeeded: dict[str, int] = {}

    for i, st in enumerate(steps):
        call, out = st.get("tool_call") or {}, st.get("tool_output") or {}
        name, status = call.get("name", ""), out.get("status", "success")
        flags = []
        if permitted and name not in permitted:
            flags.append({"kind": "not_permitted", "level": "bad", "text": "tool not permitted"})
        missing = [a for a in schemas.get(name, {}) if a not in (call.get("arguments") or {})]
        if missing:
            flags.append({"kind": "missing_argument", "level": "bad", "text": "missing argument: " + ", ".join(missing)})
        if status == "error":
            # a retry = same tool, every argument of the failed call kept (missing ones may be added)
            failed_args = call.get("arguments") or {}
            later = next((j for j in range(i + 1, len(steps))
                          if steps[j]["tool_call"].get("name") == name
                          and (steps[j].get("tool_output") or {}).get("status") == "success"
                          and all((steps[j]["tool_call"].get("arguments") or {}).get(k) == v
                                  for k, v in failed_args.items())), None)
            if later is not None:
                flags.append({"kind": "error_recovered", "level": "ok", "text": f"tool error, recovered at step {later}"})
            else:
                flags.append({"kind": "error_not_recovered", "level": "bad", "text": "tool error, never retried successfully"})
        elif _key(call) in succeeded:
            flags.append({"kind": "repeat", "level": "bad", "text": f"repeats step {succeeded[_key(call)]}, which had already succeeded"})
        else:
            succeeded.setdefault(_key(call), i)
        review.append({"index": i, "tool": name, "arguments": call.get("arguments") or {},
                       "status": status, "output": {k: v for k, v in out.items() if k != "status"}, "flags": flags})
        findings += [f | {"step": i} for f in flags if f["level"] == "bad"]

    coverage = None
    if plan:
        # match reference steps to distinct successful calls of the same tool, best argument agreement first
        success = [i for i, st in enumerate(steps) if (st.get("tool_output") or {}).get("status") == "success"]
        args_of = lambda i: steps[i]["tool_call"].get("arguments") or {}  # noqa: E731
        pairs = sorted(((sum(_same(args_of(i).get(k), v) for k, v in p["tool_call"]["arguments"].items()), -j, -i, j, i)
                        for j, p in enumerate(plan) for i in success
                        if steps[i]["tool_call"].get("name") == p["tool_call"]["name"]), reverse=True)
        match: dict[int, int] = {}
        used: set[int] = set()
        for *_, j, i in pairs:
            if j not in match and i not in used:
                match[j] = i
                used.add(i)
        expected = [p["tool_call"]["name"] for p in plan]
        matched = [j in match for j in range(len(plan))]
        for j, i in sorted(match.items()):
            # exact values (amounts, identifiers, dates) must match the reference plan
            wrong = [f"{k}={args_of(i).get(k)!r} (expected {v!r})" for k, v in plan[j]["tool_call"]["arguments"].items()
                     if _checkable(v) and k in args_of(i) and not _same(args_of(i)[k], v)]
            if wrong:
                flag = {"kind": "wrong_value", "level": "bad", "text": "wrong value: " + ", ".join(wrong)}
                review[i]["flags"].append(flag)
                findings.append(flag | {"step": i})
        missing_tools = [t for t, ok in zip(expected, matched) if not ok]
        coverage = {"expected": expected, "matched": matched, "missing": missing_tools,
                    "done": sum(matched)}
        if missing_tools:
            findings.append({"kind": "plan_incomplete", "level": "bad", "step": None,
                             "text": "never completed: " + ", ".join(missing_tools)})
    return {"steps": review, "findings": findings, "coverage": coverage}


def _agreement(prediction: str, findings: list[dict]) -> dict:
    cats = {FINDING_CATEGORY[f["kind"]] for f in findings}
    if not cats:
        ok = prediction == "no_failure"
        text = ("The model and the supervisor checks agree: no failure found." if ok else
                "The model reports a failure that the simple checks do not see. It may be a subtle "
                "failure, or a false alarm.")
        return {"agree": ok, "text": text, "rule_categories": []}
    if prediction in cats or (prediction in STOP_EARLY and "premature_completion" in cats):
        return {"agree": True, "text": "The model and the supervisor checks point to the same failure.",
                "rule_categories": sorted(cats)}
    names = ", ".join(display_name(c) for c in sorted(cats))
    text = (f"Disagreement: the checks point to {names}, the model says {display_name(prediction)}. "
            "Read the step review before trusting the diagnosis.")
    return {"agree": False, "text": text, "rule_categories": sorted(cats)}


def analyze(model: Any, trace: dict, plan: list[dict] | None = None, expected: list[str] | None = None) -> dict:
    res = model.diagnose(trace)
    b = res["baseline"]
    pred = b["prediction"]
    top = sorted(b["probas"].items(), key=lambda kv: kv[1], reverse=True)[:5]
    checks = supervisor_checks(trace, plan)
    agreement = _agreement(pred, checks["findings"])
    # A successful retry is invisible to the model: say it explicitly (measured: benchmark.json, atlas+fault)
    recovered = any(f["kind"] == "error_recovered" for s in checks["steps"] for f in s["flags"])
    caveat = ("The agent hit a tool error and recovered by retrying. The model cannot tell a successful "
              "retry from a failure to recover (measured on the test missions), so trust the step review here."
              if recovered and pred == "failure_to_recover" else "")

    expectation = None
    if expected:
        hit = pred in expected
        expectation = {"expected": expected, "expected_names": [display_name(c) for c in expected], "match": hit}
    return {
        "diagnosis": {
            "prediction": pred, "name": display_name(pred), "explanation": CATEGORY_INFO.get(pred, ""),
            "confidence": b["probas"][pred], "healthy": pred == "no_failure",
            "top": [{"label": c, "name": display_name(c), "p": p} for c, p in top],
            "cues": [t for t, _ in b["top_terms"]], "model": b["model"], "ms": b["ms"],
        },
        "recommendation": CATEGORY_FIX.get(pred, ""),
        "checks": checks,
        "agreement": agreement,
        "caveat": caveat,
        "expectation": expectation,
        "final_answer": trace.get("final_answer", ""),
        "model_input": res["model_input"],
        "n_steps": len(trace.get("agent_trajectory") or []),
    }
