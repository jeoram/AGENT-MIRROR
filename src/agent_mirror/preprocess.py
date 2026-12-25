"""Text normalization, identical to notebook 03.

This module is the single source of truth for normalization: the demo and the
prediction script use it so that, at inference time, the model sees exactly the
same text as during training.

Full pipeline for an AgentFailureBench trace (or a trace typed in the demo):

    text = model_text(record)          # = normalize_text(render(record, "strict"))
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any, Mapping

from .config import MAIN_VIEW
from .render import render

MAX_CHARS = 24000   # head+tail truncation of the text_model field (notebook 03)

_HEXLOOK = r"(?=[0-9a-fA-F]*[a-fA-F])(?=[0-9a-fA-F]*\d)"   # at least one letter AND one digit
RULES = [
    ("ansi",      re.compile(r"\x1b\[[0-9;?]*[A-Za-z]"), ""),
    ("email",     re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"), "<EMAIL>"),
    ("secret",    re.compile(r"\b(?:sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_\-]{16,}\b"), "<SECRET>"),
    ("url",       re.compile(r"https?://[^\s)\]>\"']+"), "<URL>"),
    ("uuid",      re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    ("timestamp", re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"), "<TS>"),
    ("memaddr",   re.compile(r"\b0x[0-9a-fA-F]{6,}\b"), "<ADDR>"),
    ("hex",       re.compile(r"\b" + _HEXLOOK + r"[0-9a-fA-F]{16,}\b"), "<HEX>"),
]
RULE_NAMES = [name for name, _, _ in RULES]

_CTRL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​-‏  ﻿]")
_HSPACE = re.compile("[ \t ]+")
_NLS = re.compile(r"\n{3,}")


def normalize_text(t: Any, counter: Counter | None = None) -> str:
    """NFKC, control characters removed, noisy values masked, whitespace normalized."""
    if t is None:
        return ""
    t = str(t)
    if not t:
        return ""
    t = unicodedata.normalize("NFKC", t).replace("\r\n", "\n").replace("\r", "\n")
    t = _CTRL.sub("", t)
    for name, rx, repl in RULES:
        t, n = rx.subn(repl, t)
        if counter is not None and n:
            counter[name] += n
    t = "\n".join(_HSPACE.sub(" ", line).strip() for line in t.split("\n"))
    return _NLS.sub("\n\n", t).strip()


def truncate_head_tail(t: str, max_chars: int = MAX_CHARS) -> str:
    if len(t) <= max_chars:
        return t
    marker = "\n...[TRUNCATED]...\n"
    half = (max_chars - len(marker)) // 2
    return t[:half] + marker + t[-half:]


def model_text(record: Mapping[str, Any], view: str = MAIN_VIEW) -> str:
    """Model input text for a trace: rendering (strict view by default), then normalization."""
    return truncate_head_tail(normalize_text(render(record, view)))
