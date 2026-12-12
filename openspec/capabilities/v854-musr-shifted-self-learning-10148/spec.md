# V854 MuSR shifted continuous self-learning

## REQ-V854-MUSR-SL-1: Authenticate the cohort and both C2 priors

Use the pinned Exp10146 admission and Exp10141 public role seal.
Use Exp10135 MMLU and Exp10098 RAGTruth/Summary priors.
Use each prior's localized energy head and matched probability head.
Both source runtimes and the target must use C2 with pad1024 and batch512.
Preserve source calibration. Add zero initial spline residuals.
Use TRAIN120 as STREAM120 with four ordered blocks of 30.
Keep CAL90 labels and the TEST90 evaluator vault unopened.

### SCENARIO-V854-MUSR-SL-1

Authentication rejects changed receipts, roles, features, or runtime settings.
The label reader rejects any selector outside TRAIN120 before source access.
Decode source answers only for selected TRAIN120 records.

## REQ-V854-MUSR-SL-2: Release feedback after each durable block seal

Compare frozen, spline-refit, KAN-CL, and matched probability arms for both priors.
Fit residuals only from released blocks. Preserve frozen heads.
KAN-CL anchors spline knots with Fisher and activation importance.
Reject updates that increase released-training log loss.
Report prequential Brier scores and log loss for every block and item.

### SCENARIO-V854-MUSR-SL-2

Each block seal records only earlier feedback support.
Changing future labels cannot change a sealed prediction.
Loss gradients agree with finite differences.

## REQ-V854-MUSR-SL-3: Attach five isolated online shadows

Attach COP, OCIRA, SHIFT-JEV, ExAUL, and GeoCA diagnostics for both priors.
Use released feedback only. Record thresholds before each label release.
COP uses a prior score distribution in its threshold update.
OCIRA recomputes past residuals with the current released-data head.
SHIFT-JEV reports public feature drift and diagnostic abstention.
ExAUL uses threshold experts. GeoCA uses public logit feature geometry.
Claim no formal coverage, bandit, representation, or deployment guarantee.
The shadows must change no learner state, prediction, or update.

### SCENARIO-V854-MUSR-SL-3

Compare shadow-enabled and shadow-disabled processes. Require exactly zero prediction difference.
Record support counts of 0, 30, 60, and 90 for each prior.

## REQ-V854-MUSR-SL-4: Recover from a real process exit

Force exit code 73 after the second block seal and before its feedback release.
Resume from the authenticated checkpoint in a new process.
Require identical final checkpoint bytes and exactly zero prediction difference.

### SCENARIO-V854-MUSR-SL-4

Run separate full, crash, and resume processes. Require exit codes 0, 73, and 0.
Reject changed checkpoints and changed requests.

## REQ-V854-MUSR-SL-5: Publish complete evidence with scoped gates

Publish experiment10148 with seed10148, milestone2026.12.854, and the exact task identity.
Use gate_policy current_milestone_only_v1. Keep verdict_class null.
Gate owned files and tests that directly import changed modules.
Require 100.0 percent owned statement coverage without excluded statements.
Run strict types, lint, format, spec coverage, cold replay, verifier, and strict row lint.
Accept clean and info-only verifier reports. Reject warning and critical reports.
Run repository tests once as a health check with a 120-second limit.
Record all health failures and timeouts. Health must change no readiness score.
Seal public inputs, heads, and predictions with SHA256 sidecar references.
Keep the primary JSON below 10 MB. Report phase clocks and runner identity.
Report wall time without using it as a performance gate.

### SCENARIO-V854-MUSR-SL-5

Cold replay works outside the checkout without label access and rejects changed prediction bytes.
Owned tests assert the exact identity, integer seed, checksum, and final schema.
Missing checks fail readiness. Health failures leave readiness unchanged.
