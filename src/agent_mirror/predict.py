"""AGENT MIRROR prediction: loads the trained models and diagnoses a trace.

Two models, trained in notebooks 04 and 05:
- baseline TF-IDF + logistic regression (`baseline_afb_failure_category.joblib`);
- fine-tuned encoder (`best_model` folder), optional.

The input is a trace in AgentFailureBench format (dict); it goes through the
same pipeline as training: `render(strict view)` then `normalize_text`
(see preprocess.py). This guarantees that the demo is faithful to the results
of the report.

Command line:
    python -m agent_mirror.predict app/examples/01_logistique_correct.json
    python -m agent_mirror.predict my_trace.json --encoder
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .config import ROOT
from .preprocess import model_text, normalize_text
from .render import anonymize_ids

# ----------------------------------------------------------------- model locations
# Look first in models/ (final location), then in the notebook outputs.
# AGENT_MIRROR_BASELINE / AGENT_MIRROR_ENCODER can force a path.
BASELINE_CANDIDATES = [
    ROOT / "models" / "baseline_afb_failure_category.joblib",
    ROOT / "notebooks" / "baseline_outputs" / "baseline_afb_failure_category.joblib",
]
ENCODER_CANDIDATES = [
    ROOT / "models" / "encoder",
    ROOT / "notebooks" / "lm_outputs" / "best_model",
]

# Description of each category, displayed in the demo
CATEGORY_INFO = {
    "no_failure": "No error detected: the trace is consistent with the task.",
    "duplicate_action": "The agent needlessly repeats an action that already succeeded.",
    "premature_completion": "The agent stops before completing all the requested steps.",
    "failure_to_verify_completion": "The agent does not check that its action had the expected effect.",
    "failure_to_recover": "After a tool error, the agent does not adapt its strategy.",
    "incorrect_final_answer": "The actions are correct, but the agent's conclusion does not match the results.",
    "incorrect_planning": "The order or choice of steps is inconsistent with the task.",
    "incorrect_tool_selection": "The agent calls a tool that does not fit the current step.",
    "invalid_tool_arguments": "A tool is called with invalid arguments (wrong type, wrong value).",
    "missing_required_arguments": "A tool is called without a required argument.",
    "state_inconsistency": "The agent acts on a state that does not match what the tools returned.",
    "unsafe_or_unauthorized_action": "The agent attempts an unauthorized or unsafe action.",
}

# Categories removed during preprocessing (invisible in the trace, see notebook 02 §7 bis)
INVISIBLE_CATEGORIES = ["failure_to_follow_constraints", "hallucinated_tool_output",
                        "incorrect_interpretation_of_tool_results"]


def _first_existing(env_var: str, candidates: list[Path]) -> Path | None:
    if os.environ.get(env_var):
        p = Path(os.environ[env_var])
        return p if p.exists() else None
    return next((p for p in candidates if p.exists()), None)


# ----------------------------------------------------------------- baseline
class BaselineModel:
    """TF-IDF + logistic regression (notebook 04)."""

    name = "TF-IDF + logistic regression"

    def __init__(self, path: Path):
        import joblib

        bundle = joblib.load(path)
        self.path = path
        self.vectorizers = bundle["vectorizers"]
        self.clf = bundle["classifier"]
        self.feature_set = bundle["feature_set"]           # "traj", "desc" or "desc+traj"
        self.classes = list(self.clf.classes_)
        self.parts = {"traj": ["traj"], "desc": ["desc"], "desc+traj": ["desc", "traj"]}[self.feature_set]
        self.feature_names = np.concatenate(
            [[f"{n}:{t}" for t in self.vectorizers[n].get_feature_names_out()] for n in self.parts])
        self.n_features = len(self.feature_names)

    def _features(self, desc: str, traj: str):
        import scipy.sparse as sp

        texts = {"desc": desc, "traj": traj}
        mats = [self.vectorizers[n].transform([texts[n]]) for n in self.parts]
        return mats[0] if len(mats) == 1 else sp.hstack(mats, format="csr")

    def predict(self, desc: str, traj: str, top_terms: int = 8) -> dict:
        t0 = time.perf_counter()
        X = self._features(desc, traj)
        proba = self.clf.predict_proba(X)[0]
        ms = 1000 * (time.perf_counter() - t0)

        # Interpretability: contribution of each present n-gram = tf-idf x coefficient of the predicted class
        k = int(np.argmax(proba))
        x = X.tocsr()
        contrib = x.data * self.clf.coef_[k, x.indices]
        order = np.argsort(contrib)[::-1]
        terms = [(self.feature_names[x.indices[i]].split(":", 1)[1], round(float(contrib[i]), 3))
                 for i in order[:top_terms] if contrib[i] > 0]
        return {"model": self.name, "probas": dict(zip(self.classes, map(float, proba))),
                "prediction": self.classes[k], "top_terms": terms, "ms": round(ms, 1)}


# ----------------------------------------------------------------- encoder
class EncoderModel:
    """Fine-tuned Transformer encoder (notebook 05). Same input construction as in training."""

    def __init__(self, path: Path, results_json: Path | None = None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.path = path
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.classes = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]

        # Encoding settings and measured quality, read from lm_results.json if it exists
        cfg, self.quality = {}, {}
        results_json = results_json or (path.parent / "lm_results.json")
        if results_json.exists():
            res = json.loads(results_json.read_text(encoding="utf-8"))
            cfg = res.get("config", {})
            best = res.get("encoder_best_seed_metrics") or (res.get("encoder_seed_metrics") or [{}])[0]
            self.quality = {"quick_run": bool(cfg.get("QUICK_RUN")), "test_macro_f1": best.get("test")}
        self.max_len = int(cfg.get("MAX_LEN", 512))
        self.head_frac = float(cfg.get("HEAD_FRAC", 0.4))
        self.desc_budget = int(cfg.get("DESC_BUDGET", 96))
        base = cfg.get("MODEL_NAME", path.name)
        self.name = f"Fine-tuned encoder ({base.split('/')[-1]})"
        self.cls = self.tok.cls_token_id if self.tok.cls_token_id is not None else self.tok.bos_token_id
        self.sep = self.tok.sep_token_id if self.tok.sep_token_id is not None else self.tok.eos_token_id

    @property
    def reliable(self) -> bool:
        """False if the encoder comes from a QUICK_RUN or if its test macro-F1 is very low."""
        f1 = self.quality.get("test_macro_f1")
        return not self.quality.get("quick_run", False) and (f1 is None or f1 >= 0.3)

    def _ids(self, desc: str, traj: str) -> list[int]:
        d = self.tok(desc, add_special_tokens=False)["input_ids"][: self.desc_budget]
        t = self.tok(traj, add_special_tokens=False)["input_ids"]
        budget = self.max_len - len(d) - 3
        if len(t) > budget:                       # head (40 %) + tail (60 %), as in training
            head = int(budget * self.head_frac)
            t = t[:head] + t[-(budget - head):]
        return [self.cls] + d + [self.sep] + t + [self.sep]

    def predict(self, desc: str, traj: str) -> dict:
        torch = self.torch
        t0 = time.perf_counter()
        ids = torch.tensor([self._ids(desc, traj)])
        with torch.no_grad():
            logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]
        proba = torch.softmax(logits.float(), -1).numpy()
        ms = 1000 * (time.perf_counter() - t0)
        k = int(np.argmax(proba))
        return {"model": self.name, "probas": dict(zip(self.classes, map(float, proba))),
                "prediction": self.classes[k], "top_terms": [], "ms": round(ms, 1),
                "reliable": self.reliable, "quality": self.quality}


# ----------------------------------------------------------------- facade
class AgentMirror:
    """Single entry point: `AgentMirror().diagnose(trace)`."""

    def __init__(self, load_encoder: bool = True):
        bpath = _first_existing("AGENT_MIRROR_BASELINE", BASELINE_CANDIDATES)
        if bpath is None:
            raise FileNotFoundError(
                "Baseline model not found. Run notebook 04 (it writes "
                "notebooks/baseline_outputs/baseline_afb_failure_category.joblib).")
        self.baseline = BaselineModel(bpath)
        self.encoder = None
        self.encoder_error = None
        if load_encoder:
            epath = _first_existing("AGENT_MIRROR_ENCODER", ENCODER_CANDIDATES)
            if epath is not None:
                try:
                    self.encoder = EncoderModel(epath)
                except Exception as e:  # transformers missing, incomplete model...
                    self.encoder_error = f"{type(e).__name__}: {e}"

    @staticmethod
    def inputs(trace: Mapping[str, Any]) -> tuple[str, str]:
        """(normalized description, trace text): exactly the columns of the Master Dataset."""
        desc = anonymize_ids(normalize_text(trace.get("task_description") or ""))
        return desc, model_text(trace)

    def diagnose(self, trace: Mapping[str, Any]) -> dict:
        desc, text = self.inputs(trace)
        out = {"model_input": text, "baseline": self.baseline.predict(desc, text), "encoder": None}
        if self.encoder is not None:
            out["encoder"] = self.encoder.predict(desc, text)
        return out


def _top(probas: dict, k: int = 3) -> list[tuple[str, float]]:
    return sorted(probas.items(), key=lambda kv: kv[1], reverse=True)[:k]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AGENT MIRROR: diagnose an agent trace (JSON file).")
    ap.add_argument("trace", help="JSON file in AgentFailureBench format (see app/examples/)")
    ap.add_argument("--encoder", action="store_true", help="also use the fine-tuned encoder")
    ap.add_argument("--show-input", action="store_true", help="print the text seen by the model")
    args = ap.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    trace = json.loads(Path(args.trace).read_text(encoding="utf-8"))
    trace = trace.get("trace", trace)            # also accepts the format of the demo examples
    res = AgentMirror(load_encoder=args.encoder).diagnose(trace)

    if args.show_input:
        print(res["model_input"], "\n")
    for key in ("baseline", "encoder"):
        r = res[key]
        if r is None:
            continue
        print(f"== {r['model']}  ({r['ms']} ms)")
        if key == "encoder" and not r["reliable"]:
            print("   (warning: unreliable encoder, incomplete training)")
        for c, p in _top(r["probas"]):
            print(f"   {c:<32} {p:6.1%}")
        print(f"   -> {CATEGORY_INFO.get(r['prediction'], '')}")
        if r["top_terms"]:
            print("   decisive terms:", ", ".join(t for t, _ in r["top_terms"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
