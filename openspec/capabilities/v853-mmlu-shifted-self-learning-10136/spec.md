# V853 MMLU shifted online learning

Status: Implemented. Spec and tests preceded implementation.
Evidence: `results/experiment_10136_v853_mmlu_shifted_self_learning.json`.

## Requirements

- REQ-V853-MMLU-ONL-1: Authenticate MMLU public inputs and both source heads. Keep TEST300 labels unopened.
- REQ-V853-MMLU-ONL-2: Seal each STREAM360 block before feedback. Fit only released TRAIN360 labels.
- REQ-V853-MMLU-ONL-3: Log seven diagnostic shadows. Prove exact zero interference with predictions and updates.
- REQ-V853-MMLU-ONL-4: Use real subprocess exits 0, 73, and 0. Recover identical durable state.
- REQ-V853-MMLU-ONL-5: Seal TEST300 probabilities. Replay from public inputs and sealed heads without labels.
- REQ-V853-MMLU-ONL-6: Gate owned files and AST consumers. Require full statement coverage, strict types, and strict row lint.

## Scenarios

- SCENARIO-V853-MMLU-ONL-1: Reject CAL240 and TEST300 feedback before source access.
- SCENARIO-V853-MMLU-ONL-2: Compare frozen, spline, KAN-CL, and matched probability arms for both priors.
- SCENARIO-V853-MMLU-ONL-3: Log ExAUL, GeoCA, HalluField, CPR, CompCRC, PACE, and CA-OCRC as proxies.
- SCENARIO-V853-MMLU-ONL-4: Crash after block four predictions and before feedback. Resume with zero difference.
- SCENARIO-V853-MMLU-ONL-5: Reject changed predictions, code, or checksums during cold replay.
- SCENARIO-V853-MMLU-ONL-6: Accept clean and info-only verifier reports. Reject warning and critical reports.

## Method and limits

Use V840 MMLU-Pro C0 and V851 RAGTruth/QA C2 fitted spline priors.
Use Exp10078 as retained evidence for C0 and C2 equality.
Treat MMLU-Pro as the same benchmark family. Its questions and training support differ from MMLU.
Chronology means sealed stream order. It does not mean collection time.
Use twelve blocks of thirty items. Release block labels after its predictions become durable.
Use first-block public features for fixed residual transforms.
Anchor spline knots with released Fisher and activation importance.
Use equal fitting support and optimization budgets for probability controls.
Compare prequential Brier loss and log loss. Do not claim TEST300 efficacy.
Shadows use earlier feedback and public features. They do not control the learning arms.
GeoCA lacks hidden representations. CPR lacks graph search. HalluField uses one fixed token path.
ExAUL uses a diagnostic threshold-expert update. It provides no bandit or selective-risk certificate here.
Retain citations: https://arxiv.org/abs/2506.14067 and https://arxiv.org/abs/2604.27914.
Retain citations: https://arxiv.org/abs/2509.10753 and https://arxiv.org/abs/2605.08077.
Use gate_policy=current_milestone_only_v1. Run bounded repository health after owned gates.
Report time without a timing verdict. Stop measurement before 3300 seconds.
Keep primary JSON below 10000000 bytes. Hash all evidence sidecars.
Leave ops and traceability reconciliation to the conductor.
