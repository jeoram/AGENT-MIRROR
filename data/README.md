# Data

Raw datasets are **not versioned** (several files exceed GitHub's 100 MB limit).
Only their documentation and small metadata files are in the repository.

## Download

From the project root:

```bash
cd src
python -m agent_mirror.data            # AgentFailureBench only (~52 MB)
python -m agent_mirror.data --mast     # + MAScope: MAST-clean, LG-Ctrl, Inject-Mix (~157 MB)
```

Notebook 01 (`notebooks/01_Data_Collection.ipynb`) runs the same download.
Files are written to `data/raw/<dataset>/`.

## Sources

| Folder | Source (Hugging Face) | License | Used for |
|---|---|---|---|
| `raw/agent_failure_bench/` | `fahadhafeezofficial/agent-failure-bench` | CC-BY-4.0 | main task: failure category, 5 splits |
| `raw/mascope/` | `mascope/mascope-bench` | CC-BY-4.0 | auxiliary task: MAST multi-label failure modes |
| `raw/agent_trajectories/` | `cx-cmu/agent_trajectories` (gated, needs `HF_TOKEN`) | see source | optional tool catalogue, not needed by the models |

Each dataset folder keeps the upstream `README.md` (dataset card).
`data/processed/` is a scratch folder and is not versioned either.
