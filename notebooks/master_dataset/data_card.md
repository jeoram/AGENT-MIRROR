# AGENT MIRROR : Master Dataset

Rows: 11696 | Sources: agent_failure_bench, inject_mix, lg_ctrl, mast_clean

## Rows per source and split
```
split                aux  failure_recovery  hard_evaluation  test  train  validation
source                                                                              
agent_failure_bench    0               749              736   835   6352         816
inject_mix           961                 0                0     0      0           0
lg_ctrl              396                 0                0     0      0           0
mast_clean             0                 0                0    85    681          85
```

## Normalization
Rules: ansi, email, secret, url, uuid, timestamp, memaddr, hex. Replacements made: {'timestamp': 74965, 'url': 17575, 'hex': 1166, 'uuid': 536, 'email': 467, 'memaddr': 43, 'secret': 2}.
Trajectories rendered as `[STEP i]`. Model input view: `strict`, truncated head+tail to 24000 characters.

## Removals
Duplicates: 595 | scenario_id leakage: {'shared_scenario_ids': 0, 'action': 'none (official splits kept)'}
Invisible categories removed: True (failure_to_follow_constraints, hallucinated_tool_output, incorrect_interpretation_of_tool_results)

## Known limitations
- The AFB (category/subtype) and MAST (multi-label modes) taxonomies are not merged.
- MAST: `n_steps` is approximate (split on blank lines).
- `failure_step_idx`: value from the source, index base to confirm (see the check in section 3).
- LG-Ctrl / Inject-Mix: auxiliary use only ({'lg_ctrl': {'trajectory': 'trajectory', 'description': 'task_description', 'id': 'trace_id', 'meta_cols': ['trace_id', 'framework', 'guo_topology', 'task_id', 'llm_name', 'benchmark_name', 'trace_len', 'anomaly_type', 'anomaly_injected', 'complexity', 'task_type', 'task_subtype', 'iteration_count', 'note']}, 'inject_mix': {'trajectory': 'trajectory', 'description': 'task_description', 'id': 'trace_id', 'meta_cols': ['trace_id', 'framework', 'guo_topology', 'task_id', 'llm_name', 'benchmark_name', 'trace_len', 'anomaly_type', 'note']}}).
- No inter-annotator agreement available; AFB data is synthetic (`is_synthetic`).
