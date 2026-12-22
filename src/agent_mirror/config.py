"""Central configuration: paths, random seed, labels.

The whole project imports its constants from here, so that notebooks, scripts
and the demo all use exactly the same settings.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# --------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
TABLES_DIR = REPORTS_DIR / "tables"

for _d in (RAW_DIR, PROCESSED_DIR, MODELS_DIR, FIGURES_DIR, TABLES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- reproducibility
SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Set every random seed (python, numpy, torch if installed)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# --------------------------------------------------------------------------- data
AFB_REPO = "fahadhafeezofficial/agent-failure-bench"
AFB_SPLITS = ["train", "validation", "test", "hard_evaluation", "failure_recovery"]
EVAL_SPLITS = ["validation", "test", "hard_evaluation", "failure_recovery"]

MASCOPE_REPO = "mascope/mascope-bench"
MASCOPE_FILES = ["MAST-clean.jsonl", "LG-Ctrl.jsonl", "Inject-Mix.jsonl", "lofo_splits.json", "README.md"]
MASCOPE_SUBSETS = ["MAST-clean", "LG-Ctrl", "Inject-Mix"]

# Tool catalogue (gated access: Hugging Face token required, optional source)
AGENT_TRAJ_REPO = "cx-cmu/agent_trajectories"

# Label used for successful trajectories (failure_category = null in the source)
NO_FAILURE = "no_failure"

# The 14 categories of the AgentFailureBench taxonomy + "no_failure"
LABELS = [
    "no_failure",
    "incorrect_tool_selection",
    "invalid_tool_arguments",
    "missing_required_arguments",
    "hallucinated_tool_output",
    "failure_to_follow_constraints",
    "incorrect_planning",
    "premature_completion",
    "failure_to_recover",
    "incorrect_interpretation_of_tool_results",
    "state_inconsistency",
    "duplicate_action",
    "failure_to_verify_completion",
    "unsafe_or_unauthorized_action",
    "incorrect_final_answer",
]

# Input view used by the main protocol (see render.py)
MAIN_VIEW = "strict"
