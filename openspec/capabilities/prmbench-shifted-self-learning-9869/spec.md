# PRMBench shifted self-learning (Exp9869)

## REQ-REPORT-9869-AUTH — Local authority and blindness
Authenticate Exp9861, Exp9862, Exp9867 and frozen Exp9838 heads. The head pin is
sha256:f32bbef049c95917b86ec2dd77c96732d20ef1602e764f7788b515ef0a378508.
Own all cohort, decision, label and learner helpers locally. Executable imports
of Exp9868 or another V833 static module are forbidden. Authenticate opaque
label bytes, but decode only explicitly permitted TRAIN300/CAL100 scalars.
Assert test200_label_access_count == 0 at every checkpoint and publication.
Validate 600 unique public identities, 300/100/200 roles, unique questions,
feature identities, fixed TEST200, and the admission operator override of
15 blocks of 20 ordered by answer length then selection order.

## REQ-REPORT-9869-LEARN — Causal FR-11 adaptation
Run frozen_fever_prior, adaptive_localized_energy,
adaptive_probability_length_rich, adaptive_scale_bias,
adaptive_kan_tsl_refit and legacy_1d_adaptive_kan_tsl. Use corresponding frozen
FEVER offsets; zero residuals reproduce those offsets exactly. Freeze feature
scales from public first-block features before feedback. Fit cumulative released
TRAIN300 labels with identical ridge-logistic optimization. CAL100 logloss may
accept or roll back a candidate, but CAL100 must never enter fitting. The full
vector KAN refit learns all 16 feature weights, spline coefficients and bounded
temperature; legacy 1D KAN changes only a spline of the frozen scalar plus
temperature. Report numerical optimization diagnostics and stream metrics.

## REQ-REPORT-9869-RECOVERY — E2E-020 real hard exit
Seal a whole block and fsync its pending-release checkpoint before labels.
Run fresh uninterrupted, crash and resume OS processes with actual exit codes
0/73/0. Crash with block 7 pending and 140 released labels. Require identical
complete states and exit_73_resume_max_abs_diff == 0.0 for stream and TEST200.
Reject checkpoint, request, phase and label-count drift.

## REQ-REPORT-9869-SHADOWS — Non-interfering causal telemetry
Record CA-OCRC capacity-limited randomized delayed tracking with inverse
probability weighting, BayesianPRM reliability/conservatism belief, OCS coupled
feature/residual shift shielding and measured DeltaPRM likelihood gain.
Carry V832-V825 telemetry: e-Closure, CAEA, CARE, MIG, LACI (2611.37953), COP,
Retrospective-OCP, SAFER, SCoRE and older monitors. State explicit formulas and
limits. These are descriptive paper-inspired proxies, not theorem reproductions.
MIG requires extra reference-answer passes and must be marked unmeasured.
No shadow changes primary predictions, updates, calibration or release order.
Earlier traces must not depend on future labels. Bind before/after learner hashes.

## REQ-REPORT-9869-SEAL — Frozen online TEST200 export
Export all six arms on 200 unopened TEST200 items, source transforms, heads,
block heads and stream decisions. Bind every sidecar with SHA256. Cold replay
from outside the checkout must reproduce every prediction and reject rehashed
tampering. Leave TEST200 efficacy evaluation to Exp9870; report a descriptive
null verdict when the current code qualifies, not an independent efficacy claim.

## REQ-REPORT-9869-GATES — Current code only
Use gate_policy=current_milestone_only_v1. Owned pytest and any existing tests
that import owned code must run. Require 100.0% statement coverage with zero
exclusions of both new executable files, including genuine hard-exit children.
Require ruff check, ruff format --check, mypy --strict, spec references, AST
import inventory, cold replay, adversarial_verify JSON normalized max_severity=0,
and strict verdict-row lint before canonical publication. Missing checks fail.
Run the full tests/python suite once after gates under a process safety cap;
record every failure and timeout in health_run with affects_gate=false. Health
and wall-clock measurements do not affect readiness or verdict. Flush phase
boundaries and subprocess heartbeats at most 45 seconds apart. Measurement
budget 3300s, verification reserve 1200s, publication reserve 300s, cap 4800s.

## Scenarios
- SCENARIO-REPORT-9869-AUTH: reject identity, feature, hash and label-role drift.
- SCENARIO-REPORT-9869-LEARN: exact priors, analytic gradients, causal fits and rollback.
- SCENARIO-REPORT-9869-RECOVERY: real 0/73/0 and exact whole-state equality.
- SCENARIO-REPORT-9869-SHADOWS: prior-only telemetry and state noninterference.
- SCENARIO-REPORT-9869-SEAL: cold replay and tamper rejection.
- SCENARIO-REPORT-9869-GATES: missing work fails; historical failures never gate.
