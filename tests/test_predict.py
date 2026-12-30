"""Unit tests of the prediction model (TF-IDF + logistic regression).

Run from the project root:   python -m pytest tests/test_predict.py -q

Goal: prove that the output of the model is well formed on every demo example.

  1. Probabilities : each one is between 0 and 1, and they sum to 1.
  2. Classes       : the model knows exactly the 12 documented categories.
  3. Prediction    : the predicted category has the highest probability.
  4. Determinism   : the same trace always gives the same result.

These tests are skipped if the baseline model of notebook 04 is missing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_mirror.predict import (  # noqa: E402
    BASELINE_CANDIDATES, CATEGORY_INFO, INVISIBLE_CATEGORIES, AgentMirror)

EXAMPLES = sorted((ROOT / "app" / "examples").glob("*.json"))

pytestmark = pytest.mark.skipif(not any(p.exists() for p in BASELINE_CANDIDATES),
                                reason="notebook 04 not run")
on_every_example = pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)


@pytest.fixture(scope="module")
def model() -> AgentMirror:
    return AgentMirror(load_encoder=False)


def diagnose(model: AgentMirror, path: Path) -> dict:
    """Diagnosis of a demo example, without the computation time (it changes at each run)."""
    trace = json.loads(path.read_text(encoding="utf-8"))["trace"]
    result = model.diagnose(trace)["baseline"]
    result.pop("ms")
    return result


def test_examples_are_found():
    assert EXAMPLES, "no example in app/examples: the tests below would check nothing"


@on_every_example
def test_probabilities_sum_to_one(model, path):
    probas = diagnose(model, path)["probas"].values()
    assert all(0 <= p <= 1 for p in probas)
    assert sum(probas) == pytest.approx(1.0)


@on_every_example
def test_twelve_classes(model, path):
    classes = set(diagnose(model, path)["probas"])
    assert len(classes) == 12
    assert classes == set(CATEGORY_INFO)
    assert not classes & set(INVISIBLE_CATEGORIES)


@on_every_example
def test_prediction_has_highest_probability(model, path):
    result = diagnose(model, path)
    assert result["probas"][result["prediction"]] == max(result["probas"].values())


@on_every_example
def test_same_trace_gives_same_result(model, path):
    first = diagnose(model, path)
    assert diagnose(model, path) == first                                # same model, called twice
    assert diagnose(AgentMirror(load_encoder=False), path) == first      # model loaded again from disk
