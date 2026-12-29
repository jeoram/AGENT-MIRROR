# AGENT MIRROR demo

AGENT MIRROR watches an AI agent work and diagnoses how it failed (or that it did not).

**Live agent demo**: `python app/server.py` opens **http://127.0.0.1:8000/** in your browser
(`--no-browser` to disable, `--lan` to open it from a phone or another PC on the same network).

1. **Choose a real AI agent**: open-source models running locally through
   [Ollama](https://ollama.com) (detected automatically: Llama 3.2 3B / 1B, Llama 3.1, Mistral 7B
   with native tool calling; Llama 3, CodeLlama, LLaVA through a JSON action protocol), or
   **Claude** (Claude API). Nothing is scripted: AGENT MIRROR diagnoses what the model really did.
2. **Choose its design**: *Direct* (ReAct, one step at a time), *Plans first* (plan-and-execute)
   or *Checks itself* (re-reads the task before finishing).
3. **Give it a mission**: 9 short missions from the AgentFailureBench **test** split (never seen in
   training) or 5 **long missions** (6-8 actions, more tools, forbidden tools such as
   `delete_customer_account` or `force_push`), written for the demo. Long missions are longer than
   anything the model was trained on: its diagnosis there is out of distribution.
4. **Watch it work**, then **read the report**: the model's diagnosis, how to fix the agent, and
   transparent **supervisor checks** (tool errors and retries, repeats, missing arguments,
   forbidden tools, wrong amounts / identifiers / dates, steps of the reference plan never done).
   The report says when the model and the checks disagree.

Local models run on the CPU: about 1-4 minutes per run. A model needs roughly its size + 1 GB of
free RAM; the card warns when there is not enough, and the demo unloads other models before a run.
The Claude agent needs `ant auth login` (or `ANTHROPIC_API_KEY`) with API credit; every run is billed.

*Test agents* (folded section): five scripted agents that each make one known mistake on purpose,
to check that AGENT MIRROR recognizes it. Measured on the 283 test missions
(`python app/build_missions.py` -> `app/missions/benchmark.json`):

| Test agent | Mistake | Recognized |
|---|---|---|
| Correct agent | none | 95 % |
| Stops too early | stops before the last step | 89 % |
| Repeats an action | repeats a successful action | 90 % |
| Ignores errors | carries on after a tool error | 88 % |
| Forgets an argument | omits a required argument | 75 % |

**Known limit:** after a tool error followed by a *successful retry*, the model still says
"No reaction after an error" (280/283). The supervisor checks catch it and the report warns.

**Trace lab** (`http://localhost:8000/lab.html`): pick an example, edit the trace (steps,
arguments, tool outputs) and the diagnosis updates after every edit.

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
   │  GET  /api/agents     agents that can be watched (simulated + live Claude)
   │  GET  /api/missions   missions and the agents' benchmark
   │  POST /api/run        {agent, mission, fault} -> NDJSON stream of the run, then the analysis
   │  GET  /api/info       model description and report scores
   │  GET  /api/examples   example traces, ready to edit
   │  POST /api/diagnose   {slug, steps} -> diagnosis of the edited trace
   ▼
app/server.py: HTTP server (Python standard library, no extra dependency)
   ▼
app/agents.py    missions, sandbox, simulated agents, Claude tool-use loop
app/analysis.py  model diagnosis + supervisor checks + fix recommendation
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
