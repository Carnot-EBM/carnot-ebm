# V835 Victris conditional conformal and continual control

Status: implemented with owned tests. Qualification is enforced by the V835 runner.
FR-11. Experiment 9889. Spec and tests preceded implementation.

## Requirements

- REQ-VICTRIS-CFC-9889: Use separate fixed difficulty strata with bounded
  nonconformity scores. Shrink each stratum's nominal risk by
  sqrt(log(2G/delta)/(2n)); use the bounded maximum when risk is exhausted.
  Use the n+1 conformal order statistic otherwise. Unknown strata abstain.
- REQ-VICTRIS-FDR-9889: Test the unsupported-claim null with upper-tail,
  add-one conformal p-values from an independent unsupported-claim reference.
  Apply BH step-up across each action's claims. Only rejected unsupported
  nulls support acceptance. Do not interpret unrejected claims as factual.
- REQ-VICTRIS-UQ-9889: Aggregate bounded paraphrase nonconformity scores in
  arcsine-square-root space. Report the mean and population variance.
  Add one standard deviation before inverse transformation and clipping.
- REQ-VICTRIS-DUET-9889: Alternate projections onto old-task zero-change
  constraints and new-task desired-response constraints. Normalize directions
  so duplicate and zero rows do not change projections. Reject infeasibility.
- REQ-VICTRIS-POLICY-9889: Implement deterministic v36_exp9889 legal action
  selection atop the frozen v35 policy. Use all four controllers before
  feedback. Release feedback only after a decision; preserve old constraints.
- REQ-VICTRIS-ELO-9889: Append v36 to the authenticated 35-generation archive.
  Fit synthetic Bradley-Terry pair outcomes from actual fixture utilities.
  Calibrate intervals on 31 independent blocks and evaluate on 64 fresh
  blocks per generation. Report all 630 pairs and 36 ratings without an
  index-based utility bonus. These are synthetic ratings, not arena strength.
- REQ-VICTRIS-QUALIFY-9889: Gate only on completed current-code checks,
  zero-exclusion 100.0 percent statement coverage of both new Python files,
  ruff, format, strict mypy, spec references, source custody, outside-checkout
  replay, adversarial maximum severity zero and strict row consistency.
  Inspect importers using AST only. Include all consumer tests in owned checks;
  require zero pre-existing non-test importers. Gate measured reply ticks only
  against the external 1000 ms limit. No other timing threshold is a gate.
- REQ-VICTRIS-ARTIFACT-9889: Publish experiment_id integer 9889, exact task_id
  exp9889-victris-cfc-citeguard-duet, milestone 2026.12.835 and gate_policy
  current_milestone_only_v1. Record durable UTC start/end timestamps, disjoint
  monotonic phase spans, source hashes, checks and reproducibility checksum.
  Record no model load, zero generated tokens, no oracle, seed 9889.
  No heldout matches means verdict_class null. Qualified offline work yields
  complete_null_victris_v36_cfc_citeguard_duet and ready score 1.
  Failed owned checks prevent canonical publication. Run bounded repository
  health after gates, recording ran/passed/failed/timeouts/wall_time_s and
  affects_gate=false. Health cannot change any verdict or readiness score.

## Scenarios and limits

- SCENARIO-VICTRIS-CFC-9889: Easy/hard residual distributions produce different
  thresholds. Sparse groups fall back to 1.0. Assume IID samples within fixed
  strata and a fixed score function. This finite-strata surrogate does not
  reproduce the paper's continuous quantile regression or fixed-point solver.
- SCENARIO-VICTRIS-FDR-9889: Ties, empty rejections and a nontrivial step-up
  distinguish BH from a per-claim cutoff. Assume exchangeable unsupported
  reference scores and independent or PRDS null p-values within an action.
  No cross-tick FDR guarantee. The cited CiteGuard-RAG paper describes RAG
  validation, not conformal BH or ICML acceptance; BH is operator-requested.
- SCENARIO-VICTRIS-UQ-9889: Permuting views preserves the aggregate; conflicting
  views widen it. Assume meaning-preserving views and aligned calibration/test
  pipelines. State key permutations are finite proxy views, not learned LLM
  paraphrases; no proxy training, hidden states or arbitrary-shift coverage.
- SCENARIO-VICTRIS-DUET-9889: Coupled constraints preserve old responses and
  match desired new responses; duplicate/zero rows work; conflicts fail.
  Assume compatible finite linear Jacobians. Local linear response preservation
  is not a nonlinear model retention theorem or the complete DUET optimizer.
- SCENARIO-VICTRIS-QUALIFY-9889: Missing checks, source/sidecar/row tampering and
  importer gaps fail closed. Health failures leave a qualified offline null.

References verified 2026-12-06: https://arxiv.org/abs/2603.27403,
https://arxiv.org/abs/2609.15830, https://arxiv.org/abs/2610.04239,
https://arxiv.org/abs/2611.29269. No live arena or model-strength claim.
