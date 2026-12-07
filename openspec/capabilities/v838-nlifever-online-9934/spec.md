# V838 NLI-FEVER causal online learning (Exp9934)

## Requirements

- REQ-REPORT-9934-1: Authenticate Exp9926, Exp9927, Exp9932, Exp9838 and Exp9894 and their public feature/head sidecars by SHA256. Own all numerical and label helpers locally; import no Exp9933 code.
- REQ-REPORT-9934-2: Predict each of twelve ordered thirty-item TRAIN360 blocks before scalar-only release of that block. Decode no CAL240 or TEST300 labels. Preserve both archived frozen priors and fit six adaptive arms, including the Summ warm start, matched probability control, two-parameter Platt adapter, full-vector cubic spline KAN-TSL and per-knot anchored KAN-CL.
- REQ-REPORT-9934-3: Durably seal pending predictions; genuinely exit73 after six released blocks; resume in a fresh child. All eight arms and final TEST300 predictions must equal an uninterrupted fresh child bit for bit.
- REQ-REPORT-9934-4: Freeze post-block12 weights and cryptographically bind online_predictions.json and online_prediction_seal.json. Outside-checkout replay recomputes every prediction without opening labels.
- REQ-REPORT-9934-5: Record causal non-interfering diagnostic shadows for V838 and V837 through V825, explicitly distinguishing cached-feature proxies from paper reproductions and certificates.
- REQ-REPORT-9934-6: Publish exact experiment_id=9934 (integer), task_id=exp9934-nlifever-shifted-self-learning and milestone=2026.12.838. Keep only label_access_count=360 at top level; place block_count=12 and block_size=30 within stream_schedule. No top-level numeric alias of label_access_count is permitted.
- REQ-REPORT-9934-7: Gate only owned checks and actual importers under current_milestone_only_v1: owned pytest, 100 percent statements without exclusions, ruff/check-format, strict mypy, spec coverage, AST isolation, recovery, cold replay, raw adversarial max_severity=0 with zero TAUTOLOGY flags and strict verdict-row lint. Run one bounded repository health suite afterward with affects_gate=false.
- REQ-REPORT-9934-8: Start monotonic timing at runner entry, append disjoint spans without mtime, flush phase/child/block progress, stop measurement by 3300s, and reserve verification/publication within 4800s. Elapsed durations do not affect scientific verdicts.

## Scenarios

- SCENARIO-REPORT-9934-1: Tampered authority, forbidden label role, invalid feature schema or altered checkpoint fails closed.
- SCENARIO-REPORT-9934-2: All initial adaptive predictions equal their corresponding prior; analytic gradients match finite differences including nonzero per-knot penalties; released-data loss guards prevent regressions.
- SCENARIO-REPORT-9934-3: Real OS child exits 0/73/0, with exactly 180 released labels at crash and identical complete states after recovery.
- SCENARIO-REPORT-9934-4: Sealed scores replay exactly; tampering and duplicate top-level label counts are rejected. TEST efficacy remains unmeasured.

## Implementation status

Implemented after the initial failing test run. All eight owned tests pass with 100.0 percent statement coverage (541 statements across module and CLI; zero missing or excluded lines). Real child exits 0/73/0 recover bit-exactly. The canonical runner records repeatable gating and bounded health evidence in its artifact; ops and traceability reconciliation is conductor-owned for this task.
