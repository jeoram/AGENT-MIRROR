"""Build the missions of the live demo and measure the simulated agents.

Run from the project root (needs data/raw/agent_failure_bench/test.jsonl, see data/README.md):
    python app/build_missions.py

Writes:
    app/missions/missions.json   one mission per domain (first trace without failure, >= 3 steps,
                                 in file order: no cherry-picking on the model's answers)
    app/missions/benchmark.json  for each simulated agent, the diagnoses of the baseline over ALL
                                 the test traces without failure (283), so the demo can say how
                                 often each behavior is recognized.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(APP_DIR))

from agent_mirror.predict import AgentMirror  # noqa: E402
from agents import BENCHMARK_FILE, MISSIONS_FILE, SIMULATED_AGENTS, mission_from_record, simulated_trace  # noqa: E402

RAW_TEST = ROOT / "data" / "raw" / "agent_failure_bench" / "test.jsonl"


def main() -> int:
    if not RAW_TEST.exists():
        print(f"Missing {RAW_TEST}: download the data first (data/README.md).")
        return 1
    rows = [json.loads(line) for line in RAW_TEST.open(encoding="utf-8")]
    clean = [r for r in rows if r["failure_category"] is None]          # no failure
    missions_all = [mission_from_record(r) for r in clean]

    curated, seen = [], set()
    for m in missions_all:
        if m["domain"] not in seen and len(m["plan"]) >= 3:
            seen.add(m["domain"])
            curated.append(m)
    MISSIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    MISSIONS_FILE.write_text(json.dumps(curated, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(curated)} missions -> {MISSIONS_FILE.relative_to(ROOT)}")

    model = AgentMirror(load_encoder=False)
    runs = [(a["id"], False) for a in SIMULATED_AGENTS] + [("atlas", True)]   # + Atlas facing a tool failure
    bench = {"split": "test", "n_missions": len(missions_all), "model": model.baseline.name, "agents": {}}
    for agent_id, fault in runs:
        preds = collections.Counter(
            model.baseline.predict(*model.inputs(simulated_trace(agent_id, m, fault)))["prediction"]
            for m in missions_all)
        expected = next(a["expected"] for a in SIMULATED_AGENTS if a["id"] == agent_id)
        key = agent_id + ("+fault" if fault else "")
        hit = sum(preds[c] for c in expected)
        bench["agents"][key] = {"expected": expected, "recognized": hit, "rate": round(hit / len(missions_all), 3),
                                "predictions": dict(preds.most_common())}
        print(f"  {key:12s} recognized {hit}/{len(missions_all)} ({hit / len(missions_all):.0%})  {dict(preds.most_common(3))}")
    BENCHMARK_FILE.write_text(json.dumps(bench, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"benchmark -> {BENCHMARK_FILE.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
