"""Data download and loading.

The JSONL files published on the Hugging Face Hub are downloaded directly
(instead of `datasets.load_dataset`): this is more robust to version changes of
the `datasets` library, and the raw files stay inspectable in `data/raw/`.

Command line:
    python -m agent_mirror.data            # AgentFailureBench only (~52 MB)
    python -m agent_mirror.data --mast     # + MAScope: MAST-clean, LG-Ctrl, Inject-Mix (~157 MB)
"""
from __future__ import annotations

import argparse
import json
import shutil
import urllib.request
from pathlib import Path

import pandas as pd

from .config import (AFB_REPO, AFB_SPLITS, AGENT_TRAJ_REPO, MASCOPE_FILES, MASCOPE_REPO,
                     MASCOPE_SUBSETS, NO_FAILURE, RAW_DIR)

HF_URL = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

AFB_META_FILES = ["README.md", "LIMITATIONS.md", "metadata/failure_taxonomy.json"]


def _download(repo: str, path: str, dest: Path, force: bool = False) -> Path:
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = HF_URL.format(repo=repo, path=path)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "agent-mirror-student-project"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)
    return dest


def download_afb(force: bool = False) -> Path:
    out = RAW_DIR / "agent_failure_bench"
    for s in AFB_SPLITS:
        _download(AFB_REPO, f"dataset/{s}.jsonl", out / f"{s}.jsonl", force)
    for p in AFB_META_FILES:
        _download(AFB_REPO, p, out / p, force)
    return out


def download_mast(force: bool = False) -> Path:
    out = RAW_DIR / "mascope"
    for p in MASCOPE_FILES:
        _download(MASCOPE_REPO, p, out / p, force)
    return out


# --------------------------------------------------------------------------- loading
def read_jsonl(path: Path) -> pd.DataFrame:
    """Read a JSONL file line by line (pd.read_json(lines=True) concatenates the whole file
    into a single string and exhausts memory on MAST-clean, 132 MB)."""
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame([json.loads(line) for line in f if line.strip()])


def load_afb(splits: list[str] | None = None) -> pd.DataFrame:
    """Load AgentFailureBench into a single DataFrame with a `split` column.

    Adds `label` = failure_category, or "no_failure" when the trajectory succeeded.
    """
    d = download_afb()
    frames = []
    for s in splits or AFB_SPLITS:
        df = read_jsonl(d / f"{s}.jsonl")
        df["split"] = s
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df["failure_category"].fillna(NO_FAILURE)
    return df


def load_taxonomy() -> dict[str, dict]:
    """Official definitions of the 14 categories (used by the demo to explain predictions)."""
    path = download_afb() / "metadata" / "failure_taxonomy.json"
    cats = json.loads(path.read_text(encoding="utf-8"))["categories"]
    return {c["name"]: c for c in cats}


def load_mascope(subset: str = "MAST-clean") -> pd.DataFrame:
    """Load a MAScope subset: MAST-clean, LG-Ctrl or Inject-Mix."""
    if subset not in MASCOPE_SUBSETS:
        raise ValueError(f"unknown subset {subset!r}, expected {MASCOPE_SUBSETS}")
    d = download_mast()
    return read_jsonl(d / f"{subset}.jsonl")


def load_mast() -> pd.DataFrame:
    return load_mascope("MAST-clean")


def get_hf_token() -> str | None:
    """Non-interactive Hugging Face token: HF_TOKEN variable, Colab secret, then local cache."""
    import os

    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore

        token = userdata.get("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    try:
        import huggingface_hub

        return huggingface_hub.get_token()
    except Exception:
        return None


def load_agent_trajectories(n: int = 500) -> pd.DataFrame | None:
    """Sample of the cx-cmu/agent_trajectories tool catalogue (gated dataset).

    Returns None if no token is available or access is denied:
    this source is optional, the rest of the project does not depend on it.
    The result is cached in data/raw/agent_trajectories/sample.jsonl.
    """
    from itertools import islice

    cache = RAW_DIR / "agent_trajectories" / "sample.jsonl"
    if cache.exists() and cache.stat().st_size > 0:
        df = read_jsonl(cache)
        if len(df) >= n:
            return df.head(n)
    token = get_hf_token()
    if not token:
        print("cx-cmu/agent_trajectories: no HF token (set HF_TOKEN) -> source skipped")
        return None
    try:
        from datasets import load_dataset

        stream = load_dataset(AGENT_TRAJ_REPO, split="train", streaming=True, token=token)
        df = pd.DataFrame(list(islice(stream, n)))
    except Exception as e:  # access not granted, network, datasets version...
        print(f"cx-cmu/agent_trajectories unavailable: {type(e).__name__}: {str(e)[:150]}")
        return None
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_json(cache, orient="records", lines=True, force_ascii=False)
    return df


def load_mast_lofo() -> list[dict]:
    return json.loads((download_mast() / "lofo_splits.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mast", action="store_true", help="also download MAScope (MAST-clean, LG-Ctrl, Inject-Mix)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print("AgentFailureBench ->", download_afb(a.force))
    if a.mast:
        print("MAScope ->", download_mast(a.force))
