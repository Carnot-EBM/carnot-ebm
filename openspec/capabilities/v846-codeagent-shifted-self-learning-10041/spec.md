# V846 CodeAgent shifted self-learning (Exp10041)

FR-11; milestone 2026.12.846. Blinded online prediction seal for Exp10042.
Gate policy: `current_milestone_only_v1`; historical health never changes gates.

## Requirements

- **REQ-REPORT-10041-AUTH**: Authenticate SHA256-pinned Exp10039 STREAM180,
  TEST180 and public roster views, Exp9907 README L_pad=512 heads, and Exp9987
  ACL L_pad=1024 heads. Preserve archived transforms, feature order, shared
  length removal and calibration temperatures. Target CodeAgent L_pad=1024.
  Never import the separate Exp10040 static experiment or read evaluator bytes.
- **REQ-REPORT-10041-CAUSAL**: Score and durably seal each of six blocks of 30
  before releasing its TRAIN180 labels. Fit only released cumulative support.
  Select allowed source Parquet metadata offsets before Python label decoding.
  CAL150 and TEST180 annotations remain unopened. Record seal/release events
  and released-training logloss rollback decisions. Frozen heads never update.
- **REQ-REPORT-10041-ARMS**: Run matched frozen localized energy, probability
  length rich, combined rich and KAN priors from README and ACL. For both origins
  independently adapt localized energy, probability length rich, combined rich,
  KAN-TSL full feature projection refit, KAN-CL and KAN-TSL 1D legacy. All start
  with zero residuals. Legacy fits only a spline on fixed archived logits;
  refit learns the feature projection, spline and bounded temperature. KAN-CL
  uses cumulative normalized Fisher and activation importance, per-knot anchors
  and masked optimization, inspired by 2605.12306; no backbone update is claimed.
- **REQ-REPORT-10041-SHADOWS**: Run SLICE 2610.13855 fresh-reference conformal
  e-values with a predictable earlier-block alternative and product martingale,
  e-GAI online testing wealth, CARE dual-bound safety, Betting e-CRC, PACE,
  Configuration-Shift 2608.01460, UP-OCP, OLCP and IPW-OCP diagnostics. Record
  before-release parameters and after-release feedback. All shadows are read-only
  observers. Compare sequential runs with shadows enabled and disabled and
  require exactly 0.0 confirmatory prediction difference. Disclose synthetic
  null/logging assumptions and diagnostic approximations; no target guarantee.
- **REQ-REPORT-10041-RECOVERY**: E2E-020 uses independent uninterrupted exit0,
  genuine os._exit(73) after block-six seal and before release, and resumed exit0
  children. Require identical complete state/checkpoint bytes and 0.0 maximum
  prediction difference, with the pending release applied once.
- **REQ-REPORT-10041-SEAL**: SHA256-bind prequential STREAM180 and final TEST180
  predictions, heads and public replay inputs. Cold replay runs outside checkout
  with PYTHONPATH absent and without any label-reader call. TEST180 label access
  count is zero and verdict_class is the string `null` for Exp10042 one-shot use.
- **REQ-REPORT-10041-GATES**: Gate only owned code and AST-discovered test
  consumers. Require owned pytest, 100.0% statement coverage with zero exclusions,
  AST importer check, ruff, format check, mypy --strict, spec coverage, recovery,
  outside-checkout replay, adversarial verifier and strict row lint before
  canonical publication. Missing, failed or unrun checks fail closed. Unified
  verifier accepts clean max_severity=-1/exit0/no flags and info-only
  max_severity=0/exit1/all-info flags; warnings and criticals fail closed.
  Run bounded `.venv/bin/pytest tests/python -q` after gates as health only,
  recording ran/passed/failed/timeouts/wall_time_s and affects_gate=false.
  Timing is measured, never an efficacy or readiness test.
- **REQ-REPORT-10041-ARTIFACT**: Require exact integer experiment_id 10041,
  integer random_seed 10041, task_id exp10041-codeagent-shifted-self-learning,
  milestone 2026.12.846, gate_policy and SHA256 reproducibility checksum.
  Include required rows, per-unit rows, diagnostics, recovery, coverage, gate
  receipts, model provenance, MODEL_SPECS=[], no_model_load, verifier_is_oracle=false.
  Record runner-entry clock before numerical imports, runner identity, UTC task
  timestamps, clock reference and disjoint append-only monotonic spans for launch,
  input_load, compute, owned_gates, cold_replay, artifact_gates, health_run and
  publication. Print flushed progress at all phase boundaries and at least every
  60 seconds in long subprocess waits. Compute ends by 3300s; task cap is 4800s.

## Scenarios

- **SCENARIO-REPORT-10041-CRASH**: Five releases plus a durably sealed sixth
  block survive real exit73 and match uninterrupted state after resume.
- **SCENARIO-REPORT-10041-CLI**: Worker, blinded replay and orchestrator execute
  gates before canonical publication and preserve measured entry clock spans.
- **SCENARIO-REPORT-10041-ADVERSARY**: Tampered hashes, invalid prior schema,
  forbidden label roles, bad metadata, missing gates and verifier warnings fail.

## Verification

Owned tests: tests/python/test_v846_codeagent_shifted_self_learning_10041.py.
The runner performs E2E-020 on actual retained inputs, independently of mocks.
The conductor reconciles ops/status.md, ops/changelog.md and BMAD after exit.
