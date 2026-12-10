# V848 ARC prospective energy

## REQ-V848-AI2SCIENCE-STATIC-1

Authenticate Exp10068, the role seal, and all fifteen retained head authorities.
Use official TRAIN360, CAL240, and TEST300 roles without overlap.
Keep TEST source annotations and the evaluator vault closed.

### SCENARIO-V848-AI2SCIENCE-STATIC-1

Reject source, role, feature, or head hash drift before fitting.
Reject TEST annotation requests before file access.

## REQ-V848-AI2SCIENCE-STATIC-2

Fit ten item heads using TRAIN360 labels only.
Choose temperatures and candidate cuts using five TRAIN folds.
Use symmetric CGM features for the paired in-domain arms.
Load sixteen unchanged heads from fifteen retained authorities.

### SCENARIO-V848-AI2SCIENCE-STATIC-2

Check fold isolation and exact transfer parameter equality.
Freeze all learned parameters before decoding CAL240.

## REQ-V848-AI2SCIENCE-STATIC-3

Calibrate all policies on CAL240 only.
Implement SCRC-I stage selection, DKW coverage correction, and augmented-loss CRC.
Compute CTRC upper-tail L-statistics with a conservative DKW envelope.
Implement batched bootstrap and Dirichlet weighted-average CRC with batch correction.
Seal BCEA accept, abstain, and evidence-request actions under a fixed request budget.
Record betting e-CRC, Kotte feasibility, and SLICE positive-score diagnostics.
Use Pure-CAL240 fixed-sequence Clopper-Pearson calibration with minimum support 29.
Keep the primary alpha at 0.1 and delta at 0.05.
Report secondary arms and targets as diagnostics.
Do not claim deployment guarantees from the balanced cohort.
Do not claim fresh evidence acquisition or anytime-valid SLICE products.

### SCENARIO-V848-AI2SCIENCE-STATIC-3

Check exact binomial bounds, tail weights, monotone losses, and convex batch weights.
Check action partitions and the evidence-request budget.
Distinguish actionable loss from conditional risk among accepted answers.

## REQ-V848-AI2SCIENCE-STATIC-4

Seal SHA256-bound heads and label-free TEST300 predictions before evaluator access.
Refit numerical evidence during outside-checkout replay.
Reject rehashed prediction, parameter, aggregate, code, or source drift.

### SCENARIO-V848-AI2SCIENCE-STATIC-4

Run the real CLI outside the checkout with PYTHONPATH removed.
Reject a rehashed candidate with changed evidence.

## REQ-V848-AI2SCIENCE-STATIC-5

Gate only owned files and tests found through AST imports.
Require strict types, lint, format, spec links, replay, and artifact checks.
Measure 100.0 percent owned statements with no exclusions.
Accept only loaded clean or information-only unified verifier reports.
Run bounded repository health after gates and record every failure and timeout.
Keep health results independent from verdicts and readiness scores.

### SCENARIO-V848-AI2SCIENCE-STATIC-5

Test verifier severities minus one, zero, one, and two.
Fail readiness when a required check is absent or fails.
Check strict imports from defining modules.

## REQ-V848-AI2SCIENCE-STATIC-6

Publish exact task identity, seed, checksums, provenance, per-item metrics, and all calibration summaries.
Use gate policy current_milestone_only_v1 in every scored artifact.
Start phase clocks at runner entry and flush phase progress.
Stop measurement within 3300 seconds.
Keep model specifications empty and generator weights unchanged.

### SCENARIO-V848-AI2SCIENCE-STATIC-6

Assert milestone 2026.12.848, experiment 10069, and task exp10069-ai2science-prospective-energy.
Assert integer seed 10069 and SHA256 checksums.
Assert zero TEST label access and a closed evaluator vault.
