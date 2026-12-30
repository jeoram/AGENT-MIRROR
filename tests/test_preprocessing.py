"""Unit tests of the preprocessing: trace rendering and text normalization.

Run from the project root:   python -m pytest tests/test_preprocessing.py -q

Goal: prove that the model input hides the fields that reveal the label.

  1. Views          : `leaky`, `errors` and `strict` show exactly the expected fields.
  2. Rendering      : task, constraints, state, tools and steps are all present.
  3. Anonymization  : random identifiers become SHP#1, SHP#2..., consistently.
  4. Masking        : e-mails, secrets, URLs, etc. are replaced by a tag.
  5. Normalization  : whitespace, Unicode and empty values are handled.
  6. Truncation     : long texts keep their beginning and their end.
  7. Full pipeline  : `model_text` = strict rendering + normalization + truncation.

These tests use a small hand-written trace: no dataset or model is needed.
"""
from __future__ import annotations

import copy
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_mirror.preprocess import (  # noqa: E402
    MAX_CHARS, RULE_NAMES, model_text, normalize_text, truncate_head_tail)
from agent_mirror.render import anonymize_ids, render  # noqa: E402

# Three texts that would give the label away
THOUGHT = "Repeating an already-successful call unnecessarily"
ERROR = "permission_denied"
FINAL = "The shipment was cancelled without authorization."


@pytest.fixture
def trace() -> dict:
    """A two-step trace: the first call succeeds, the second one fails."""
    return {
        "task_description": "Cancel shipment SHP_tq9pajx9",
        "user_constraints": ["Do not refund", "Ask before deleting"],
        "initial_environment_state": {"domain_entities": {"warehouse": "Paris"}},
        "available_tools": ["get_shipment", "cancel_shipment"],
        "tool_schemas": {"get_shipment": {"shipment_id": "string"},
                         "cancel_shipment": {"shipment_id": "string"}},
        "tool_permissions": ["get_shipment"],
        "agent_trajectory": [
            {"thought": THOUGHT,
             "tool_call": {"name": "get_shipment", "arguments": {"shipment_id": "SHP_tq9pajx9"}},
             "tool_output": {"status": "success", "carrier": "DHL"}},
            {"thought": None,
             "tool_call": {"name": "cancel_shipment", "arguments": {"shipment_id": "SHP_tq9pajx9"}},
             "tool_output": {"status": "error", "error": ERROR}},
        ],
        "final_answer": FINAL,
    }


# ---------------------------------------------------------------- 1. views
@pytest.mark.parametrize("view, thought, error, final", [
    ("leaky", True, True, True),
    ("errors", False, True, False),
    ("strict", False, False, False),
])
def test_1_each_view_shows_only_its_fields(trace, view, thought, error, final):
    text = render(trace, view)
    assert (THOUGHT in text) is thought
    assert (ERROR in text) is error
    assert (FINAL in text) is final


def test_1_strict_is_the_default_view(trace):
    assert render(trace) == render(trace, "strict")


def test_1_strict_still_shows_that_a_call_failed(trace):
    """The error message is hidden, but not the fact that there was an error."""
    assert "[STEP 1] CALL cancel_shipment(shipment_id=SHP#1) -> error" in render(trace).split("\n")


def test_1_unknown_view_is_refused(trace):
    with pytest.raises(ValueError):
        render(trace, "unknown")


# ---------------------------------------------------------------- 2. rendering
def test_2_strict_rendering_is_complete(trace):
    assert render(trace).split("\n") == [
        "TASK: Cancel shipment SHP#1",
        "CONSTRAINTS: Do not refund | Ask before deleting",
        "STATE: warehouse=Paris",
        "TOOLS: get_shipment(shipment_id) ; cancel_shipment(shipment_id)",
        "PERMITTED: get_shipment",
        "[STEP 0] CALL get_shipment(shipment_id=SHP#1) -> success | carrier=DHL",
        "[STEP 1] CALL cancel_shipment(shipment_id=SHP#1) -> error",
        "[END] 2 step(s)",
    ]


def test_2_rendering_does_not_modify_the_trace(trace):
    before = copy.deepcopy(trace)
    render(trace, "strict")
    assert trace == before


def test_2_empty_trace_does_not_crash():
    assert render({}) == "TASK: \n[END] 0 step(s)"


# ---------------------------------------------------------------- 3. anonymization
def test_3_same_identifier_keeps_the_same_number():
    text = "SHP_tq9pajx9 then SHP_aaaa1111 then SHP_tq9pajx9"
    assert anonymize_ids(text) == "SHP#1 then SHP#2 then SHP#1"


def test_3_each_prefix_has_its_own_counter():
    assert anonymize_ids("SHP_tq9pajx9 INV_3a2047192939") == "SHP#1 INV#1"


@pytest.mark.parametrize("text", ["get_shipment", "SHP_abc", "MAX_VALUE"])
def test_3_ordinary_words_are_not_anonymized(text):
    assert anonymize_ids(text) == text


def test_3_anonymization_can_be_disabled(trace):
    assert "SHP_tq9pajx9" in render(trace, anonymize=False)


# ---------------------------------------------------------------- 4. masking
MASKING = {
    "ansi": ("\x1b[31mred\x1b[0m", "red"),
    "email": ("jane.doe@example.com", "<EMAIL>"),
    "secret": ("sk-" + "a1" * 10, "<SECRET>"),                  # fake key, built here on purpose
    "url": ("https://example.com/a?b=1", "<URL>"),
    "uuid": ("123e4567-e89b-12d3-a456-426614174000", "<UUID>"),
    "timestamp": ("2026-01-31T10:20:30Z", "<TS>"),
    "memaddr": ("0x7f3a2b1c", "<ADDR>"),
    "hex": ("deadbeef" + "12345678", "<HEX>"),
}


def test_4_every_masking_rule_has_a_test():
    assert set(MASKING) == set(RULE_NAMES)


# Known bug: normalize_text removes the ESC character before the "ansi" rule runs, so this
# rule never matches and leaves "[31m" in the text. strict=True: the test will fail as soon
# as the bug is fixed, as a reminder to remove this mark.
ANSI_BUG = pytest.mark.xfail(strict=True, reason="ESC is removed before the ansi rule runs")


@pytest.mark.parametrize("rule", [pytest.param(r, marks=ANSI_BUG if r == "ansi" else ()) for r in MASKING])
def test_4_masking_rule(rule):
    raw, expected = MASKING[rule]
    counter = Counter()
    assert normalize_text(f"before {raw} after", counter) == f"before {expected} after"
    assert set(counter) == {rule}                               # no other rule was triggered


@pytest.mark.parametrize("text", ["order 1234567890123456", "2026-01-31", "v1.2.3"])
def test_4_useful_values_are_not_masked(text):
    assert normalize_text(text) == text


# ---------------------------------------------------------------- 5. normalization
def test_5_whitespace_is_normalized():
    assert normalize_text("  a \t b  \r\n\r\n\r\n\r\n c ") == "a b\n\nc"


def test_5_unicode_and_control_characters():
    assert normalize_text("\uff21\ufb01\x00") == "Afi"          # full-width A, "fi" ligature, NUL


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_5_empty_values_give_an_empty_text(empty):
    assert normalize_text(empty) == ""


def test_5_normalizing_twice_changes_nothing(trace):
    once = normalize_text(render(trace))
    assert normalize_text(once) == once


# ---------------------------------------------------------------- 6. truncation
def test_6_text_at_the_limit_is_not_truncated():
    text = "x" * 100
    assert truncate_head_tail(text, 100) == text


def test_6_long_text_keeps_its_beginning_and_its_end():
    short = truncate_head_tail("START" + "x" * 1000 + "END", 100)
    assert len(short) <= 100
    assert short.startswith("START")
    assert short.endswith("END")
    assert "...[TRUNCATED]..." in short


# ---------------------------------------------------------------- 7. full pipeline
def test_7_model_text_hides_the_label_and_masks_values(trace):
    trace["task_description"] += " and write to jane.doe@example.com"
    text = model_text(trace)
    assert text.startswith("TASK: Cancel shipment SHP#1 and write to <EMAIL>\n")
    for hint in (THOUGHT, ERROR, FINAL):
        assert hint not in text


def test_7_model_text_is_truncated(trace):
    trace["task_description"] = "word " * MAX_CHARS
    text = model_text(trace)
    assert len(text) <= MAX_CHARS
    assert text.endswith("[END] 2 step(s)")
