# V848 causal ARC-Challenge self-learning

Status: implemented. The runner requires validation before publication.

## REQ-V848-AI2SCIENCE-ONLINE-1

Authenticate Exp10068 public views and V840 MMLU-Pro and V845 TruthfulQA prior heads.
Require matching pad length 512 for all three sources.
Keep source feature transforms and prior spline temperatures.

### SCENARIO-V848-AI2SCIENCE-ONLINE-1

Reject changed evidence, wrong roles, duplicate items, and changed stream order.

## REQ-V848-AI2SCIENCE-ONLINE-2

Score twelve blocks of thirty TRAIN360 items before each feedback release.
Fit spline residuals from released labels only.
Compare frozen priors, spline refits, and knot importance consolidation for each prior.
Record rollback guards and per-block losses.

### SCENARIO-V848-AI2SCIENCE-ONLINE-2

Each seal records earlier support only. Each release follows its durable seal.
Reject TEST300 and CAL240 label requests before reading source bytes.

## REQ-V848-AI2SCIENCE-ONLINE-3

Run SCRC-I, CTRC, CSA, BB-CRC, BCEA, SLICE, e-GAI, CARE, and PACE diagnostic shadows.
Use earlier blocks for each threshold and bet.
Report each proxy and its limits. Claim no deployment risk certificate.
Require exact prediction and learner state equality with shadows enabled and disabled.

### SCENARIO-V848-AI2SCIENCE-ONLINE-3

Compare independent shadow-enabled and shadow-disabled executions. Require maximum absolute difference 0.0.

## REQ-V848-AI2SCIENCE-ONLINE-4

Run real independent children with exit codes 0, 73, and 0.
Exit after saving a pending prediction block, before reading its labels.
Require identical recovered state bytes and maximum absolute prediction difference 0.0.

### SCENARIO-V848-AI2SCIENCE-ONLINE-4

Resume a durable pending release exactly once. Reject checkpoint hash drift.

## REQ-V848-AI2SCIENCE-ONLINE-5

Seal online TEST300 predictions without opening TEST300 labels or the evaluator vault.
Replay probabilities outside the checkout without a label reader.
Bind public inputs, learned heads, predictions, and owned code with SHA256 hashes.

### SCENARIO-V848-AI2SCIENCE-ONLINE-5

Cold replay accepts original evidence. It rejects changed probabilities and changed hashes.

## REQ-V848-AI2SCIENCE-ONLINE-6

Use current_milestone_only_v1 gates and integer seed 10070.
Emit experiment 10070, task exp10070-ai2science-shifted-self-learning, and milestone 2026.12.848.
Require all owned checks and direct importing tests. Require 100.0 percent owned statement coverage.
Use the unified verifier for clean, info, warn, and critical reports.
Record disjoint phase timings, entry clocks, provenance, rows, and bounded repository health.
Keep repository health and measured duration outside readiness decisions.

### SCENARIO-V848-AI2SCIENCE-ONLINE-6

Clean and info reports pass. Warning and critical reports fail.
Missing checks fail readiness. Health failures cannot change readiness.
