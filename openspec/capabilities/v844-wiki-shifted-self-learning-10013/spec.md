# V844 Wikipedia causal shifted self-learning (Exp10013)

## Requirements

- REQ-REPORT-10013-AUTH: Authenticate Exp10011 STREAM360 and original matched
  16-dimensional localized-energy and 14-dimensional probability features, the
  Exp9838 FEVER L_pad=512 heads and Exp9987 ACL L_pad=1024 heads. Preserve each
  archived head's normalization and temperature. Never import Exp10012.
- REQ-REPORT-10013-CAUSAL: Predict and durably seal each of twelve blocks of thirty
  before decoding that block's TRAIN360 scalar labels. Updates may use only
  released blocks. CAL240 and TEST300 outcomes remain unopened. Compare the two
  localized-energy arms, two matched probability controls, FEVER-initialized
  KAN-CL per-knot refit, and both frozen priors. Reject any update that increases
  released-training log loss.
- REQ-REPORT-10013-RECOVERY: Independent uninterrupted, exit73 and resume children
  must yield exits 0/73/0 and identical complete numeric trajectories, including
  pending block predictions, learner heads and consolidation state.
- REQ-REPORT-10013-SHADOWS: Configuration-Shift empirical plug-in bounds and
  fragility-aware mosaic calibration, causal relative-Mahalanobis PACE,
  cost-aware ACI, CPV trajectory CRC, UP-OCP, OLCP and Counterfactual IPW-OCP
  are diagnostic shadows. State hashes must prove zero interference. Calibration
  uses only prior released prequential scores; no formal target coverage claim.
- REQ-REPORT-10013-SEAL: SHA256-bind all online and TEST300 predictions, archived
  block heads and public replay inputs before any TEST300 label access. Cold
  replay outside the checkout reproduces every score without label decoding.
- REQ-REPORT-10013-GATES: Gates use current owned code plus its AST-discovered
  importing tests. Require 100.0% statements, zero exclusions, ruff, format,
  strict mypy, spec coverage, recovery, cold replay, unified verifier and strict
  row lint. Clean and info-only verifier reports pass; warnings and criticals
  fail closed. Missing or unrun checks fail. Historical health never affects gates.
- REQ-REPORT-10013-ARTIFACT: Publish exact integer experiment_id=10013,
  task_id=exp10013-wiki-shifted-self-learning, milestone=2026.12.844,
  integer random_seed=10013, reproducibility_checksum and
  gate_policy=current_milestone_only_v1. Report no_model_load provenance, honest
  descriptive stream comparisons, 360 stream items, twelve blocks, zero TEST300
  accesses, checks, coverage, non-gating bounded repository health, runner-entry
  monotonic disjoint append-only phase spans and UTC task timestamps.

## Scenarios

- SCENARIO-REPORT-10013-CAUSAL: Block b seals with exactly 30*b earlier outcomes;
  changing unreleased outcomes cannot alter earlier predictions.
- SCENARIO-REPORT-10013-CRASH: Hard exit73 at pending block six resumes exactly.
- SCENARIO-REPORT-10013-TAMPER: Modified authority, features, seals, checkpoints,
  identities or prediction bytes fail authentication or replay.
- SCENARIO-REPORT-10013-CLI: Gate checks precede time-limited full pytest health;
  only a qualified concrete candidate replaces the canonical JSON.
