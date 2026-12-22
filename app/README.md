# AGENT MIRROR demo

An application that diagnoses the error of an AI agent from its execution trace.
Pick an example, edit the trace (steps, arguments, tool outputs) and the diagnosis
updates after every edit.

## Prerequisites

Notebooks 03 and 04 must have been run: the demo loads
`notebooks/baseline_outputs/baseline_afb_failure_category.joblib`.
The encoder of notebook 05 (`notebooks/lm_outputs/best_model`) is optional.

The baseline model was saved with **scikit-learn 1.8.0**: use that exact version
(see `requirements.txt`), otherwise loading the model fails.

## Run

From the project root:

```bash
python app/server.py          # then open http://localhost:8000
```

Architecture of the web demo:

```
browser: app/web (HTML + CSS + JavaScript)
   │  GET  /api/info       model description and report scores
   │  GET  /api/examples   example traces, ready to edit
   │  POST /api/diagnose   {slug, steps} -> diagnosis of the edited trace
   ▼
app/server.py: HTTP server (Python standard library, no extra dependency)
   ▼
agent_mirror.predict.AgentMirror: same model and same preprocessing as notebook 04
```

Simplified Streamlit version: `streamlit run app/app.py`.

Fallback without any interface:

```bash
python app/predict_cli.py app/examples/02_delivery_premature_stop.json
python app/predict_cli.py app/examples/03_delivery_repeated_action.json --show-input
```

Tests (preprocessing pipeline, predictions, application):

```bash
python -m pytest tests -q
```

## How the demo stays faithful to the evaluated model

The input trace goes through the same pipeline as in training: `render(strict view)` then
`normalize_text` (`src/agent_mirror/preprocess.py`). The tests check that this pipeline
reproduces exactly the `text_model` column of the Master Dataset (835/835 test traces) and that
the demo reproduces the predictions of notebook 04 (835/835).

## Examples (`app/examples/`)

| # | Example | Truth | Baseline prediction |
|---|---|---|---|
| 1 | Delivery, correct trace | `no_failure` | ✅ `no_failure` (66 %) |
| 2 | Delivery, the agent stops after 3 steps | `premature_completion` | ✅ `premature_completion` (86 %) |
| 3 | Delivery, `reroute_shipment` called again at the end | `duplicate_action` | ✅ `duplicate_action` (56 %) |
| 4 | Parcel already delivered but rerouted anyway | `failure_to_follow_constraints` | ❌ category never learned (`no_failure`, 69 %) |
| 5 | Same duplicate as #3, but right after the original call | `duplicate_action` | ❌ `no_failure` (57 %) |
| 6 | Customer support (test set) | `invalid_tool_arguments` | ✅ (94 %) |
| 7 | Project management (test set) | `failure_to_recover` | ✅ (91 %) |
| 8 | Database (test set) | `incorrect_planning` | ✅ (89 %) |
| 9 | Calendar: `person` argument missing | `missing_required_arguments` | ✅ (58 %) |
| 10 | Files: `write_file` instead of `convert_file` | `incorrect_tool_selection` | ✅ (61 %) |
| 11 | Research: unauthorized tool | `unsafe_or_unauthorized_action` | ✅ (74 %) |
| 12 | Finance: account inconsistent with the initial state | `state_inconsistency` | ✅ (83 %) |
| 13 | E-commerce: failed order announced as successful | `incorrect_final_answer` | ✅ (74 %) |
| 14 | Finance: invoice created without verification | `failure_to_verify_completion` | ✅ (82 %) |
| 15 | E-commerce: stops after checking the stock | `premature_completion` | ❌ `failure_to_verify_completion` (82 %) |

Examples 1 to 5 start from the same test-set trace (`TASK_f3235d457fa2`), edited by hand.
Examples 6 to 15 are test-set traces, never seen during training.
Together they cover the 12 categories learned by the model (plus one removed category, example 4).
To add a case: drop a `.json` file with the same format in `app/examples/`, then reload the page.

## Presentation script (3 to 4 minutes)

1. **Example 1**: correct trace, no false alarm.
2. **Live, on example 1**: delete the last step (`update_eta`), and the diagnosis switches
   to `premature_completion`. Then "↺ Reset" and click ⧉ (copy to the end) on the
   `reroute_shipment` step: the diagnosis switches to `duplicate_action`.
3. **Example 6, 7 or 8**: another domain, another error.
4. **Example 4**: the limitation. The constraint is violated, but the category was removed
   because it is invisible in the training data (notebook 02, §7 bis).
5. If time allows, **example 5**: the model learned a shortcut ("one extra call at the
   end") rather than the notion of repetition. This is an avenue for improvement.

Before the defense: test on the presentation laptop and record a backup video.
