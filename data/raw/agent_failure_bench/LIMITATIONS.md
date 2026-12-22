# Limitations

Read this before using AgentFailureBench for training, evaluation, or commercial purposes.

## 1. Single canonical template per domain
Each of the 10 domains has **one** task template (one objective phrasing, one canonical tool
sequence). Diversity across the 12,000 records comes from parameter sampling (which entities, dates,
amounts, IDs) and which of the 14 failure categories was injected, not from varied phrasing or varied
task structures within a domain. A model that memorizes "in the `ecommerce` domain, the tools are
always called in this order" will do artificially well. If you need template-diversity, treat this as
a starting scaffold to extend with additional templates per domain, or supplement with real
trajectory logs.

## 2. Synthetic, mocked tool outputs — not live execution
No tool call in this dataset was executed against a real API, database, or file system. Tool outputs
are procedurally constructed to be internally consistent (an ID returned by one step is the ID used by
the next), but they are not the actual behavior of any real system. Environments and entity pools
(15 person names, 12 companies, 12 cities, 10 products) are small closed sets — do not assume the
dataset reflects the entity diversity of production systems.

## 3. Labels are generation-time ground truth, not independently verified
Every label (`failure_category`, `evaluation_labels`, `correct_action`, etc.) is correct **by
construction** — it's true because of how the record was built, not because a human annotator or a
second model independently reviewed it. This is a real strength for training (labels are noise-free)
but a real limitation for claiming the dataset reflects the messiness of real annotated data, where
labelers disagree and edge cases are ambiguous. No inter-annotator agreement statistic exists for this
release because no second annotation pass was performed.

## 4. Split leakage resistance is instance-level, not template-level
As detailed in `DATA_GENERATION.md`, splits are de-duplicated by exact scenario content
(domain + sampled parameters + failure category + difficulty), so no identical task instance appears
in two splits. But because each domain has only one template, the *template itself* — its sentence
structure and canonical tool sequence — necessarily appears in every split. This dataset is not
suitable, as-is, for evaluating template-level generalization; group by `domain` if you need a
held-out-template-style evaluation instead.

## 5. Short trajectories
Average trajectory length is 2.6 steps (min 1, max 5). Real agent tasks — especially in software
development or long-horizon research assistance — can run to dozens of steps. This dataset is aimed at
the tool-selection/argument/recovery granularity of failure, not long-horizon planning drift.

## 6. Difficulty labels are assigned, not measured
`difficulty` (`easy`/`medium`/`hard`) is sampled per record; it is not derived from any measured
model-failure-rate calibration. Treat it as a coarse, self-reported stratification variable, not a
validated difficulty score.

## 7. Domain coverage is broad but shallow
10 domains, 3–4 tools each, is enough to exercise every entry in the 14-category failure taxonomy
per domain, but each domain's tool surface is a simplified stand-in for what a production integration
(a real CRM, a real ticketing system) actually exposes.

## Commercial use
The dataset is synthetic, contains no real personal data, and is released under CC BY 4.0 (see
`LICENSE`), which is compatible with commercial use of the dataset content itself, including building
and selling an evaluation product on top of it. What this document does **not** claim: that the
dataset's current scale, template diversity, or annotation methodology make it competitive with a
production-grade commercial benchmark without further work — the limitations above (especially #1 and
#3) are exactly what a prospective commercial licensee would want addressed first. If you intend to
commercially license *this dataset itself* (rather than a product built on it), have counsel confirm
CC BY 4.0 fits your distribution model, and consider commissioning template expansion and a human
review pass first.
