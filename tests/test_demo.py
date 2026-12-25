"""Tests of the AGENT MIRROR demo.

Run from the project root:   python -m pytest tests -q

Goal: prove that the demo shows EXACTLY the model evaluated in the report.

  1. Same input text      : the demo prepares traces like notebook 03.
  2. Same instruction     : identifiers anonymized as in training.
  3. Same predictions     : the demo reproduces the predictions of notebook 04.
  4. Faithful table       : going through the demo table does not change the trace.
  5. Invalid input refused: a malformed JSON gives a clear message, not a crash.
  6. App OK               : every example is displayed without error (Streamlit version).
  7. Faithful web API     : POST /api/diagnose gives the same diagnosis as the model,
                            and cleanly rejects an invalid trace.
  8. HTTP server OK       : the real server answers (page, API) and serves no file
                            outside app/web.

Tests 1 to 3 and 6 to 8 are skipped if notebooks 03 / 04 have not been run yet.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

# ---------------------------------------------------------------- access to the project code
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))   # our package: agent_mirror
sys.path.insert(0, str(ROOT / "app"))   # the demo form: trace_form

from agent_mirror.predict import AgentMirror  # noqa: E402
from agent_mirror.preprocess import model_text  # noqa: E402
from trace_form import FormError, form_to_trace, trace_to_form  # noqa: E402

# ---------------------------------------------------------------- files used
RAW_TEST = ROOT / "data" / "raw" / "agent_failure_bench" / "test.jsonl"                           # raw traces
MASTER_TEST = ROOT / "notebooks" / "master_dataset" / "agent_failure_bench__test.parquet"        # notebook 03
BASE_PREDS = ROOT / "notebooks" / "baseline_outputs" / "predictions_failure_category.parquet"    # notebook 04
EXAMPLES = sorted((ROOT / "app" / "examples").glob("*.json"))                                    # demo examples

needs_nb03 = pytest.mark.skipif(not (MASTER_TEST.exists() and RAW_TEST.exists()),
                                reason="notebook 03 not run")
needs_nb04 = pytest.mark.skipif(not (BASE_PREDS.exists() and RAW_TEST.exists()),
                                reason="notebook 04 not run")


# ---------------------------------------------------------------- small helpers
def raw_traces() -> dict:
    """Raw traces of the test split, indexed by task identifier."""
    from agent_mirror.data import read_jsonl
    df = read_jsonl(RAW_TEST)
    return {row["task_id"]: row for row in df.to_dict("records")}


def task_id(uid: str) -> str:
    """'afb|test|TASK_abc' -> 'TASK_abc'."""
    return uid.split("|")[-1]


def read_example(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["trace"]


# ---------------------------------------------------------------- 1. same input text
@needs_nb03
def test_1_same_text_as_notebook_03():
    raw = raw_traces()
    master = pd.read_parquet(MASTER_TEST)
    different = [row.uid for row in master.itertuples()
                 if model_text(raw[task_id(row.uid)]) != row.text_model]
    assert different == [], f"{len(different)} traces differ, e.g. {different[:3]}"


# ---------------------------------------------------------------- 2. same instruction
@needs_nb03
def test_2_same_instruction_as_notebook_03():
    raw = raw_traces()
    master = pd.read_parquet(MASTER_TEST)
    different = [row.uid for row in master.itertuples()
                 if AgentMirror.inputs(raw[task_id(row.uid)]) != (row.task_description, row.text_model)]
    assert different == [], f"{len(different)} traces differ, e.g. {different[:3]}"


# ---------------------------------------------------------------- 3. same predictions
@needs_nb04
def test_3_same_predictions_as_notebook_04():
    raw = raw_traces()
    model = AgentMirror(load_encoder=False)
    expected = pd.read_parquet(BASE_PREDS).query("split == 'test'")
    errors = 0
    for row in expected.itertuples():
        prediction = model.diagnose(raw[task_id(row.uid)])["baseline"]["prediction"]
        errors += prediction != row.y_pred
    assert errors == 0, f"{errors} predictions differ from notebook 04"


# ---------------------------------------------------------------- 4. faithful table
@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_4_table_does_not_change_the_trace(path):
    trace = read_example(path)
    after_table = form_to_trace(trace_to_form(trace))   # trace -> table -> trace
    assert model_text(after_table) == model_text(trace)


# ---------------------------------------------------------------- 5. invalid input refused
def test_5_invalid_json_is_refused_cleanly():
    table = trace_to_form(read_example(EXAMPLES[0]))
    table["steps"][0]["arguments"] = "{not json"
    with pytest.raises(FormError):
        form_to_trace(table)


# ---------------------------------------------------------------- 6. app OK
@pytest.mark.skipif(not BASE_PREDS.exists(), reason="notebook 04 not run")
def test_6_demo_displays_every_example():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not app.exception
    for title in app.selectbox[0].options:
        app.selectbox[0].select(title).run()
        assert not app.exception, f"the demo crashes on: {title}"


# ---------------------------------------------------------------- 7. faithful web API
@pytest.mark.skipif(not BASE_PREDS.exists(), reason="notebook 04 not run")
@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem for p in EXAMPLES])
def test_7_api_gives_the_same_diagnosis_as_the_model(path):
    import server   # app/server.py (the server is not started on import)
    example = server.EXAMPLES[path.stem]
    steps = trace_to_form(example["trace"])["steps"]
    response = server.diagnose({"slug": path.stem, "steps": steps})
    expected = server.MODEL.diagnose(example["trace"])["baseline"]["prediction"]
    assert response["prediction"] == expected
    assert response["modified"] is False                       # unmodified trace -> truth displayed


@pytest.mark.skipif(not BASE_PREDS.exists(), reason="notebook 04 not run")
def test_7_api_rejects_an_invalid_trace():
    import server
    slug = EXAMPLES[0].stem
    steps = trace_to_form(read_example(EXAMPLES[0]))["steps"]
    steps[0]["arguments"] = "{not json"
    with pytest.raises(FormError):
        server.diagnose({"slug": slug, "steps": steps})
    with pytest.raises(FormError):
        server.diagnose({"slug": slug, "steps": []})     # no step


# ---------------------------------------------------------------- 8. HTTP server OK
@pytest.mark.skipif(not BASE_PREDS.exists(), reason="notebook 04 not run")
def test_8_http_server_answers():
    import http.client
    import threading
    from http.server import ThreadingHTTPServer
    import server

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)      # free port chosen by the OS
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    port = httpd.server_address[1]

    def request(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request(method, path, body=body, headers={"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read()

    try:
        assert request("GET", "/")[0] == 200                           # the page
        assert request("GET", "/app.js")[0] == 200                     # the JavaScript
        status, body = request("GET", "/api/examples")
        examples = json.loads(body)
        assert status == 200 and len(examples) == len(EXAMPLES)
        status, body = request("POST", "/api/diagnose",
                               json.dumps({"slug": examples[0]["slug"], "steps": examples[0]["steps"]}))
        assert status == 200 and "prediction" in json.loads(body)
        assert request("POST", "/api/diagnose", "{not json")[0] == 400
        assert request("GET", "/../server.py")[0] == 404                # nothing outside app/web
    finally:
        httpd.shutdown()
