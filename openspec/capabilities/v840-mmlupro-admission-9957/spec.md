# V840 MMLU-Pro admission (Exp9957)

## Requirements

- REQ-REPORT-9957-CUSTODY: Authenticate retained Exp9940 and Exp9954–9956,
  their public sidecars, and all raw NPY references before admission.
  Pin public_roster.json to
  `sha256:da3eaf3e6a24e2592655432726542082fd3dca9477c7e6dc175b045d3a19896b`.
  Require 900 unique item/question identities and exact public-field projections.
  Preserve TRAIN360/CAL240/TEST300 roles. Reject labels before reading or hashing.
  Reject duplicates, missing rows, altered token/byte alignment, NaN and infinity.
- REQ-REPORT-9957-RECOMPUTE: Independently cold-reduce all 90 archived float32
  conditional/unconditional pairs in float64, including terminal spill rows.
  Compare every frozen feature and trace signal within 1e-12. Do not load a model.
- REQ-REPORT-9957-FEATURES: Publish seven values in each of
  `semantic_residual_energy` and `semantic_residual_prob_control`.
  Apply the same operators: last primary, last secondary, mean absolute spill,
  p95 absolute spill, residual mean, residual population std, primary population std.
  Energy signals are vocabulary free energy, top1/top2 margin, same-pass spill,
  and conditional-minus-unconditional token energy. Control signals are NLL,
  entropy, NLL, and conditional-minus-unconditional NLL.
  Residual equals current contrast minus the mean of all preceding contrasts;
  the first predecessor mean is zero. No fitting or label smoothing occurs.
  Cite Semantic Energy (2508.14496), Spilled Energy (2602.18671), CORTEX
  (2606.31033, June 2026), and free-energy diagnostics (2606.19404).
  Disclose frozen vocabulary-logit adaptation, uniform causal weights instead
  of CORTEX attention/hidden states, no semantic clusters, and zero
  attention-Laplacian hooks. These diagnostics measure no predictive efficacy.
- REQ-REPORT-9957-VIEWS: Hash admitted features, separate static role views,
  normalized token-trace union, and STREAM360. Stream uses only TRAIN360,
  twelve disjoint blocks of thirty, all eight domains per block, three or four
  items per domain per block, and delayed labels with fit_blocks=range(block).
  Preserve the retained domain totals; admission never reads delayed labels.
- REQ-REPORT-9957-GATES: Only owned code checks and all AST-discovered test
  importers govern readiness. Require pytest, 100.0% statements with zero
  exclusions, ruff, format, strict mypy, spec coverage, outside-checkout cold
  replay, unified adversarial verification, and strict row consistency.
  Accept clean (-1, exit 0) and info-only (0, exit 1) verifier reports.
  Reject warning, critical, malformed, missing, crashed or timed-out reports.
  Run `.venv/bin/pytest tests/python -q` once after gates with a 120-second
  process safety limit. Record all failures/timeouts in health_run;
  affects_gate=false. Timing is measured and never an admission gate.
- REQ-REPORT-9957-PUBLICATION: Publish exact integer experiment_id=9957,
  task_id=exp9957-mmlupro-admission, milestone=2026.12.840, gate_policy=
  current_milestone_only_v1 and every operator-required field.
  Initialize the clock at runner entry. Append closed disjoint monotonic spans.
  Heartbeat every 45 seconds and report each phase and every fifteen raw pairs.
  Stop measurement by 3300 seconds. Publish only after gates and bounded health.
  Hash source/code/sidecar evidence and independently rebuild claims on replay.

## Scenarios

- SCENARIO-REPORT-9957-CUSTODY: Rehashed identity, feature, trace, raw or role
  tampering fails admission; label paths and symlinks fail before byte access.
- SCENARIO-REPORT-9957-REPLAY: Clean candidate replays outside the checkout;
  changed claims, views, provenance, code hashes or phase spans fail replay.
- SCENARIO-REPORT-9957-VERIFIER: Clean and info-only pass; warnings, criticals,
  empty/malformed reports, process failure and timeout fail closed.
- SCENARIO-REPORT-9957-PUBLICATION: Tests assert exact artifact identity before
  canonical publication. Historical health failures do not change readiness.

## Implementation status

Specified before implementation. Validation receipts accompany the deliverable.
Ops and traceability reconciliation are owned by the conductor.
