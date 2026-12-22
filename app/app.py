"""AGENT MIRROR: simple demo.

Run from the project root:
    streamlit run app/app.py

How it works, in 3 steps:
  1. pick an agent trace (an example);
  2. edit its steps if you want (delete, copy, change a result);
  3. the model says which error the agent made, and why.

The model is the TF-IDF + logistic regression baseline of notebook 04.
The trace goes through exactly the same preprocessing as in training
(checked by tests/test_demo.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------- access to the project code
APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from agent_mirror.predict import CATEGORY_INFO, INVISIBLE_CATEGORIES, AgentMirror  # noqa: E402
from agent_mirror.preprocess import model_text  # noqa: E402
from trace_form import STATUSES, FormError, form_to_trace, trace_to_form  # noqa: E402
from labels import display_name  # noqa: E402  (plain-English name of each error)


# ---------------------------------------------------------------- loading (once)
@st.cache_resource(show_spinner="Loading the model…")
def load_model() -> AgentMirror:
    return AgentMirror(load_encoder=False)


@st.cache_data
def load_examples() -> dict:
    examples = {}
    for f in sorted((APP_DIR / "examples").glob("*.json")):
        ex = json.loads(f.read_text(encoding="utf-8"))
        ex["slug"] = f.stem
        examples[ex["title"]] = ex
    return examples


# ---------------------------------------------------------------- header
st.set_page_config(page_title="AGENT MIRROR", page_icon="🪞", layout="wide")
st.title("🪞 AGENT MIRROR")
st.markdown("**An AI agent carried out a task. Which error did it make?** "
            "The model only reads the agent's *actions* (tools called, arguments, results).")

# ---------------------------------------------------------------- 1. pick a trace
examples = load_examples()
title = st.selectbox("① Pick an agent trace", list(examples))
example = examples[title]

# A counter used to "restore the original trace"
if "version" not in st.session_state:
    st.session_state.version = 0
key = f"{example['slug']}_{st.session_state.version}"

original = trace_to_form(example["trace"])   # the trace as a table

left, right = st.columns([1.3, 1], gap="large")

# ---------------------------------------------------------------- 2. the trace (editable)
with left:
    st.subheader("② The agent's trace")
    st.markdown(f"**Requested task:** {original['task']}")
    if example.get("story"):
        st.caption(example["story"])

    st.markdown("**Agent steps**, in order. *Try: delete the last step, "
                "or copy a step to the bottom of the table.*")
    steps = st.data_editor(
        pd.DataFrame(original["steps"], columns=["tool", "arguments", "status", "output"]),
        key=f"steps_{key}", num_rows="dynamic", width="stretch",
        column_config={
            "tool": st.column_config.TextColumn("Tool called", width="medium"),
            "arguments": st.column_config.TextColumn("Arguments", width="large"),
            "status": st.column_config.SelectboxColumn("Result", options=STATUSES, default="success",
                                                       width="small"),
            "output": st.column_config.TextColumn("Tool response", width="large"),
        })

    if st.button("↺ Restore the original trace"):
        st.session_state.version += 1
        st.rerun()

# The full trace = the original trace, with the steps of the table
form = {**original, "steps": steps.fillna("").to_dict("records")}

# ---------------------------------------------------------------- 3. the diagnosis
with right:
    st.subheader("③ Model diagnosis")

    try:
        trace = form_to_trace(form)
    except FormError as e:
        st.error(f"Invalid input: {e}")
        st.stop()
    if not trace["agent_trajectory"]:
        st.warning("The trace contains no step.")
        st.stop()

    result = load_model().diagnose(trace)["baseline"]
    error = result["prediction"]
    confidence = result["probas"][error]

    modified = model_text(trace) != model_text(example["trace"])
    if modified:
        st.info("✏️ **Modified trace**: the model analyzes your version.")

    # Main card: the error found
    with st.container(border=True):
        icon = "✅" if error == "no_failure" else "⚠️"
        st.markdown(f"## {icon} {display_name(error)}")
        st.caption(f"category: `{error}`")
        st.write(CATEGORY_INFO.get(error, ""))
        st.progress(confidence, text=f"Model confidence: {confidence:.0%}")

    # Comparison with the correct answer (only if the trace was not modified)
    truth = example.get("truth")
    if truth and not modified:
        if truth == error:
            st.success(f"Correct ✔ (expected answer: {display_name(truth)})")
        elif truth in INVISIBLE_CATEGORIES:
            st.warning(f"Expected answer: **{display_name(truth)}**. This error is not visible in the agent's "
                       "actions: it was removed from training (known limitation of the project).")
        else:
            st.error(f"Model error ✘ (expected answer: {display_name(truth)})")
    if example.get("note") and not modified:
        st.caption(example["note"])

    # Explanation: why this choice?
    with st.expander("🔍 Why did the model choose this answer?"):
        st.markdown("**The 3 most likely hypotheses**")
        top3 = sorted(result["probas"].items(), key=lambda kv: kv[1], reverse=True)[:3]
        for label, p in top3:
            st.progress(p, text=f"{display_name(label)}: {p:.0%}")
        if result["top_terms"]:
            st.markdown("**The words of the trace that weighed the most**")
            st.markdown(" · ".join(f"`{t}`" for t, _ in result["top_terms"]))

    with st.expander("⚙️ Technical details"):
        st.markdown(f"Model: **{result['model']}** · response time: {result['ms']} ms")
        st.markdown("Exact text given to the model (`strict` view: without the agent's thoughts "
                    "or its error messages, to prevent shortcuts):")
        st.code(load_model().inputs(trace)[1], language=None)
