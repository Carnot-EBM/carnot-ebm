# V845 TruthfulQA causal shifted self-learning (Exp10027)

FR-11; milestone 2026.12.845. Pre-audit prediction seal for Exp10028.
Validation policy: `current_milestone_only_v1`. Historical health cannot alter gates.

## Requirements

- **REQ-REPORT-10027-AUTH**: Authenticate pinned Exp10019, Exp10025, Exp9799,
  Exp10012 and their public datasets, stream order and exported heads. Preserve
  source feature ordering, scales and temperatures, including the different
  General (30) and Wikipedia (29) combined-head column layouts. Never import
  the independent TruthfulQA static experiment (10026).
- **REQ-REPORT-10027-CAUSAL**: Ten sealed blocks of 30 use TRAIN300 only.
  Predictions and checkpoint are durable before the current block's release.
  The source Parquet reader selects only permitted TRAIN offsets before Python
  decoding of question/answer annotations. CAL216 and TEST300 labels and the
  evaluator vault are never opened. Every fitting support is explicitly audited.
- **REQ-REPORT-10027-ARMS**: Independently evaluate localized energy, matched
  probability/length control, combined rich, KAN-TSL refit, KAN-CL and scale/bias
  adaptation from General and Wikipedia, with frozen source priors. All start
  with zero residuals and retain the corresponding archived prior predictions.
  KAN-CL accumulates per-block normalized Fisher and activation importance,
  applies per-knot quadratic anchors and masks optimization via a fixed diagonal
  coordinate transformation. Its full feature projection and temperature can
  adapt; no backbone training or full paper reproduction is claimed.
- **REQ-REPORT-10027-SHADOWS**: SLICE normalized positive-score e-values use
  fresh Bernoulli reference simulations at a declared fixed null, a predictable
  alternative fitted on earlier releases, and product wealth. e-CRC uses
  predictable clipped Kelly bets over accepted outcomes for a predeclared
  alpha/beta/threshold grid, reporting feasibility and abstention diagnostics.
  Configuration shift, PACE, cost-aware ACI, UP-OCP, OLCP and counterfactual
  IPW-OCP remain diagnostics. Sequential learning with shadows enabled and
  disabled must have bit-for-bit identical confirmatory predictions (0.0 diff).
  Synthetic nulls/logging and exchangeability limitations must be explicit.
- **REQ-REPORT-10027-RECOVERY**: Real independent children execute 0/73/0;
  os._exit(73) occurs after block six predictions are durably saved and before
  labels release. Resume matches complete uninterrupted state and predictions.
- **REQ-REPORT-10027-SEAL**: SHA256-bind final TEST300 and prequential online
  predictions, heads, public replay inputs and recovery receipts. Cold replay
  runs outside the checkout without PYTHONPATH and never invokes a label reader.
- **REQ-REPORT-10027-GATES**: Run owned pytest and all AST-discovered consumers,
  100.0% statements with zero exclusions, ruff, format check, strict mypy,
  spec coverage, cold replay, adversarial verifier and strict row lint before
  canonical publication. Missing or unrun checks fail closed. Unified verifier
  accepts clean (-1/0/no flags) and info-only (0/1/info flags), rejects warnings
  and criticals. Run bounded `.venv/bin/pytest tests/python -q` afterwards,
  recording every observed failure/timeout separately with affects_gate=false.
- **REQ-REPORT-10027-ARTIFACT**: Exact experiment_id 10027 and integer seed 10027,
  task_id exp10027-truthfulqa-shifted-self-learning, milestone 2026.12.845,
  SHA256 reproducibility checksum, gate_policy, verdict_class null, all requested
  schema fields, no model load and zero heldout efficacy claims. Runner entry
  initializes the clock before numerical imports. Append disjoint monotonic
  launch/input_load/compute/owned_gates/cold_replay/artifact_gates/health_run/
  publication spans and UTC task timestamps. Timings are measurements, never
  efficacy/readiness tests. Stop compute by 3300s and publication by 4800s.

## Scenarios

- **SCENARIO-REPORT-10027-CRASH**: A pending sixth-block release survives a
  genuine exit 73 and is applied exactly once after resume.
- **SCENARIO-REPORT-10027-CLI**: Worker, blinded cold replay and full orchestrator
  exercise real publication gates before replacement of the canonical JSON.
- **SCENARIO-REPORT-10027-ADVERSARY**: Tampered evidence, future/CAL/TEST release,
  bad identity, invalid knots, missing gates or verifier warnings fail closed.

## Verification

Owned tests: tests/python/test_v845_truthfulqa_shifted_self_learning_10027.py.
E2E-020 uses the real process crash and recovery, independently of test mocks.
The conductor reconciles ops and BMAD documents after this task exits.
