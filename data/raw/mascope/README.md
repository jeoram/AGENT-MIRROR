---
license: cc-by-4.0
language:
- en
task_categories:
- text-classification
- other
tags:
- multi-agent-systems
- llm-agents
- failure-analysis
- topology-detection
size_categories:
- 1K<n<10K
pretty_name: MAScope Benchmark
configs:
- config_name: MAST-clean
  data_files: MAST-clean.jsonl
- config_name: LG-Ctrl
  data_files: LG-Ctrl.jsonl
- config_name: Inject-Mix
  data_files: Inject-Mix.jsonl
---

# MAScope Benchmark

Three corpora of multi-agent large language model execution traces with
communication-topology labels and multi-label failure annotations.

## Overview

Each trace has two supervised labels:

1. A **communication-topology label** in one of four canonical classes: `Layered`, `Centralized`, `Decentralized`, `Shared Message Pool` (following Guo et al., 2024).
2. A **multi-label failure annotation** across 14 categories in three groups (specification, inter-agent coordination, task verification), following the MAST taxonomy (Cemri et al., 2025).

The labels support topology classification and multi-label failure analysis.

## Corpora

| Corpus | Traces | Frameworks | Topologies | Label origin |
|---|---:|---|---|---|
| `MAST-clean` | 851 | ChatDev, Magentic, MetaGPT | Layered / Centralized / Shared Message Pool | Original MAST-14 annotations from MAST-Data |
| `LG-Ctrl` | 408 | LangGraph | All four, with 102 traces per topology | Anomaly-injection derived |
| `Inject-Mix` | 961 | AutoGen-based | Layered / Centralized / Decentralized | Anomaly-injection derived |

### MAST-clean provenance

`MAST-clean` is derived from
[MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data). It selects and
deduplicates traces from ChatDev, Magentic-One, and MetaGPT while retaining
the original MAST-14 annotations. Users of `MAST-clean` must also cite Cemri
et al., *Why Do Multi-Agent LLM Systems Fail?* The upstream code and taxonomy
are available in the
[MAST repository](https://github.com/multi-agent-systems-failure-taxonomy/MAST).

## Field schema

Rows in all three JSONL files share the following keys (per-corpus specific fields listed further below):

```json
{
  "trace_id": "unique row identifier",
  "framework": "framework name",
  "guo_topology": "one of the four topology labels",
  "task_id": "identifier shared by traces from the same task",
  "task_description": "natural-language task prompt",
  "llm_name": "model behind the trace generation",
  "benchmark_name": "task family name",
  "trajectory": "raw multi-agent execution trace text",
  "trace_len": 12345,
  "mast_annotation": {"1.1": 0, "1.2": 0, "...": 0, "3.3": 1}
}
```

Corpus-specific extra fields:

- `MAST-clean.jsonl` includes `split` (the annotator's original test/train marker).
- `LG-Ctrl.jsonl` includes `anomaly_type`, `anomaly_injected`, `complexity`, `task_type`, `task_subtype`, `iteration_count`.
- `Inject-Mix.jsonl` includes `anomaly_type`.

## Evaluation splits

`lofo_splits.json` contains the fixed leave-one-framework-out fold definitions
for `MAST-clean`. Each fold identifies two training frameworks and one held-out
framework.

## Loading

```python
from datasets import load_dataset

mast = load_dataset("mascope/mascope-bench", "MAST-clean", split="train")
lg_ctrl = load_dataset("mascope/mascope-bench", "LG-Ctrl", split="train")
inject_mix = load_dataset("mascope/mascope-bench", "Inject-Mix", split="train")

layered = mast.filter(lambda row: row["guo_topology"] == "Layered")
```

## Citation

```bibtex
@misc{mascope_benchmark_2026,
  title  = {MAScope Benchmark: Multi-Agent Execution Traces with Topology and Failure Annotations},
  author = {Anonymous},
  year   = {2026}
}
```

## Data sources and taxonomies

- The 14-code failure taxonomy and `MAST-clean` annotations come from
  [MAST-Data](https://huggingface.co/datasets/mcemri/MAST-Data).
- The four-class communication topology follows Guo (2024)'s survey classification.

## License

Released under CC-BY-4.0. Trajectories drawn from external multi-agent framework releases retain their upstream licenses; consult the corresponding upstream project before commercial redistribution.
