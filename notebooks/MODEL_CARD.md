# Model card: failure-category classifiers (AGENT MIRROR)

These models read the execution trace of an LLM agent (tool calls, arguments, statuses, outputs)
and predict the root-cause failure category among 12 classes (`no_failure` included).

**Selected model: TF-IDF + logistic regression.** The frozen Transformer does not beat it, and the
ensemble does not beat it significantly on both `test` and `hard_evaluation`, which was the rule
fixed in notebook 05_CPU, section 8.

## Models compared

| Model | Principle | Notebook |
|---|---|---|
| **TF-IDF + logistic regression** (selected) | word 1-2 grams of the trace, linear classifier | 04 |
| Frozen MiniLM + logistic regression | `sentence-transformers/all-MiniLM-L6-v2`, mean pooling into a 384-d vector, no fine-tuning, linear classifier | 05_CPU |
| Ensemble | weighted average of the probabilities of the two models above | 05_CPU |

An earlier fine-tuning attempt (notebook 05, quick run on 800 traces) reached a macro-F1 of only 0.171
on `test`: it was under-trained and is not a fair picture of a fine-tuned Transformer.
The optional Claude comparison (paid API) was not run.

## Data

- **Source**: AgentFailureBench (`fahadhafeezofficial/agent-failure-bench`, CC-BY-4.0), synthetic traces.
- **Input**: `strict` view (no agent thoughts, final answer or error messages, anonymized identifiers),
  to avoid label leakage. MiniLM also receives the task description.
- **Sizes**: train 6,352 / validation 816 / test 835 / hard_evaluation 736 / failure_recovery 749.
- **Removed classes**: `failure_to_follow_constraints`, `hallucinated_tool_output` and
  `incorrect_interpretation_of_tool_results`, because they cannot be seen in the trace.

Preparation is detailed in `master_dataset/data_card.md`.

## Hyper-parameters (chosen on validation only)

| Model | Selected | Search space |
|---|---|---|
| TF-IDF + LR | trace only, `C = 10`, balanced classes | features {description, trace, both}, C {0.3, 1, 3, 10}, class weight {none, balanced} |
| MiniLM + LR | `C = 100`, balanced classes | C {0.3, 1, 3, 10, 30, 100} |
| Ensemble | 0.8 TF-IDF + 0.2 MiniLM | TF-IDF weight 0 to 1, step 0.1 |

Fixed settings: seed 42, `MAX_LEN = 384` tokens for MiniLM, 1,000 bootstrap draws.

## Results

Macro-F1 per split:

| Split | n | TF-IDF | MiniLM | Ensemble |
|---|---|---|---|---|
| validation | 816 | 0.743 | 0.704 | 0.785 |
| test | 835 | 0.692 | 0.689 | 0.712 |
| hard_evaluation | 736 | 0.674 | 0.641 | 0.686 |
| failure_recovery | 749 | 0.667 | 0.636 | 0.693 |
| test + hard + recovery | 2,320 | 0.730 | 0.711 | 0.753 |

Difference with TF-IDF (paired bootstrap, 95 % CI; an interval that contains 0 is not significant):

| Split | MiniLM - TF-IDF | Ensemble - TF-IDF |
|---|---|---|
| validation | -0.039 [-0.075, -0.001] | +0.042 [0.027, 0.059] |
| test | -0.003 [-0.039, 0.030] | +0.020 [0.005, 0.038] |
| hard_evaluation | -0.033 [-0.060, 0.000] | +0.012 [-0.001, 0.025] |
| failure_recovery | -0.031 [-0.060, 0.000] | +0.026 [0.015, 0.041] |
| test + hard + recovery | -0.019 [-0.038, -0.000] | +0.023 [0.015, 0.031] |

The validation gains are optimistic, since the settings were chosen on that split.

### Scores without the traces already seen in training

After anonymization, some evaluation traces have exactly the same `strict` text as a training trace
(see `master_dataset/data_card.md`). They are removed here, and the same predictions are scored again:
nothing is retrained. Macro-F1, with the score on the full split in parentheses:

| Split | Removed | n kept | TF-IDF | MiniLM | Ensemble |
|---|---|---|---|---|---|
| validation | 106 (13.0 %) | 710 | 0.747 (0.743) | 0.708 (0.704) | 0.787 (0.785) |
| test | 85 (10.2 %) | 750 | 0.687 (0.692) | 0.686 (0.689) | 0.708 (0.712) |
| hard_evaluation | 24 (3.3 %) | 712 | 0.674 (0.674) | 0.639 (0.641) | 0.685 (0.686) |
| failure_recovery | 35 (4.7 %) | 714 | 0.664 (0.667) | 0.632 (0.636) | 0.689 (0.693) |
| test + hard + recovery | 144 (6.2 %) | 2,176 | 0.726 (0.730) | 0.708 (0.711) | 0.749 (0.753) |

- **The duplicates barely inflate the scores**: about 0.005 of macro-F1 at most, much less than the width of the
  confidence intervals (TF-IDF on `test`: 95 % CI [0.653, 0.717]).
- **They are easier, though**: on the 85 removed `test` traces, the accuracy of TF-IDF is 0.93, against 0.74 on the others.
- **The final choice does not change.** The ensemble still gains on `test` (+0.021, 95 % CI [0.005, 0.038]) but not
  significantly on `hard_evaluation` (+0.011, 95 % CI [-0.002, 0.024]).

To reproduce: run notebook 03, remove the evaluation rows whose `view_hash` exists in `train`, then score
`lm_outputs_cpu/predictions_tfidf_minilm_ensemble.parquet` (joined on `uid`).

Calibration on test + hard + recovery (lower is better, except accuracy):

| Model | Accuracy | ECE | Log-loss | Brier |
|---|---|---|---|---|
| TF-IDF | 0.741 | 0.162 | 0.882 | 0.400 |
| MiniLM | 0.732 | 0.083 | 0.870 | 0.384 |
| Ensemble | 0.767 | 0.186 | 0.831 | 0.377 |

Cost, measured on a 2-core CPU (GitHub Codespaces):

| Model | Latency per trace | Size | Training |
|---|---|---|---|
| TF-IDF | 0.7 ms | 0.6 MB | 0.11 min |
| MiniLM | 59.5 ms | 90.9 MB | 11.75 min (mostly the encoding of the traces) |

Per-class F1 on test + hard_evaluation:

- **Weakest classes for TF-IDF**: `premature_completion` (0.42), `missing_required_arguments` (0.48),
  `incorrect_tool_selection` (0.50), `failure_to_verify_completion` (0.52).
- **MiniLM is better** on `duplicate_action` (0.99 vs 0.86), `no_failure` (0.97 vs 0.92) and
  `failure_to_verify_completion` (0.56 vs 0.52).
- **TF-IDF is better** on `failure_to_recover` (1.00 vs 0.88), `missing_required_arguments` (0.48 vs 0.38)
  and `incorrect_tool_selection` (0.50 vs 0.44).

## Intended use

Research and teaching: a first diagnosis of why an agent failed, checked by a person.
Not intended for automatic decisions, or for agents and tools very different from the benchmark.

## Limitations

- **Synthetic, short traces**: one task template per domain, 1 to 5 steps, simulated tool outputs.
  Scores on real agent logs are unknown and probably lower.
- **Templates are shared by all splits**, so these scores do not measure generalization to new task types.
- **Surface cues**: TF-IDF relies on words such as `error` or `step`, not on an understanding of the task.
- **Frozen encoder**: this comparison says nothing about a properly fine-tuned Transformer.
- **Search range**: both classifiers selected the largest `C` of their grid (10 and 100), so a wider
  search could change the scores a little.
- **Truncation**: about 1 % of the traces exceed 384 tokens (maximum 448) and are cut for MiniLM.
- **Confidence**: with an ECE of 0.16, the confidence shown by TF-IDF should be read with care.

## Reproduce

From the project root, after `pip install -r requirements.txt`: download the data (`data/README.md`),
then run notebooks 03 and 05_CPU. Outputs are written to `lm_outputs_cpu/`.
Versions used: Python 3.13, scikit-learn 1.8.0, torch 2.8.0 (CPU), transformers 4.57.1.
