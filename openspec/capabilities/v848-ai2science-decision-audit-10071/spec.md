# V848 AI2Science decision audit

## Scope

Audit official allenai/ai2_arc ARC-Challenge TEST300 once. Use frozen predictions only.
Do not change parameters, thresholds, or upstream files. Reconcile ops through the conductor.

## Requirements

### REQ-V848-AI2SCIENCE-AUDIT-1

Authenticate Exp10062, Exp10068, Exp10069, and Exp10070 before any vault read.
Check seals, source hashes, roles, frozen heads, and zero TEST exposure.
Create an exclusive opening receipt before the single vault read. Retain TEST labels for replay.
Reject tampering and repeat openings. Never open the vault during tests or cold replay.

### REQ-V848-AI2SCIENCE-AUDIT-2

Use 10,000 paired question bootstrap draws with seed 10062. Keep artifact random_seed equal to 10071.
Use average ranks for ties. Preserve paired draws across all arms.
Declare positive only when standalone energy beats probability_length_rich on both metrics.
Require positive lower 95% bounds for AUROC gain and Brier reduction. Otherwise declare null.
Report combined_rich and symmetric CGM separately. Apply Holm correction across all reported endpoint tests.
Secondary results cannot change the primary verdict.

### REQ-V848-AI2SCIENCE-AUDIT-3

Audit all frozen CAL240 risk lanes at alpha 0.1, 0.2, and 0.4.
Include SCRC-I, CTRC upper-tail CVaR, BB-CRC, RBWA-CRC, Betting e-CRC, and Pure-CAL240 FST-CP.
Separate unconditional error, selected-stage error, and accepted conditional error.
Report Kotte feasibility floors as sample diagnostics. Report SLICE reused-reference ratios without anytime claims.
Audit BCEA accept, abstain, and evidence escalation. Never count requested evidence as acquired evidence.
Retain paper citations and scope limits. Do not claim full paper reproduction or target certificates.

### REQ-V848-AI2SCIENCE-AUDIT-4

Use TRAIN360 length cuts for TRACT tertiles. Audit all 15 sources and 16 transfer arms.
Audit all six shifted-learning heads from Exp10070. Compare each learned head with its frozen prior.
Record every item, arm, policy action, loss, and comparison in rows and per_unit_rows.
Keep undefined empty or single-class metrics explicit.

### REQ-V848-AI2SCIENCE-AUDIT-5

Gate only owned files and AST-discovered importing tests. Require 100.0% owned statement coverage without exclusions.
Run owned pytest, ruff, format, strict mypy, spec checks, cold replay, artifact verification, and row lint.
Use direct imports from defining modules. Test all four unified verifier severity branches.
Run repository pytest afterward as health only. Bound health to 300 seconds and record failures and timeouts.
Health cannot change readiness or verdict. Timing remains a measurement.

### REQ-V848-AI2SCIENCE-AUDIT-6

Publish results/experiment_10071_v848_ai2science_decision_audit.json with the required task identity and fields.
Include a SHA256 checksum, no_model_load provenance, clocks, phases, runner identity, and gate receipts.
Initialize phase timings at runner entry. Flush timestamps at every boundary and child call.
Emit heartbeats within 60 seconds. Stop measurement by 3300 seconds.
Cold replay must recompute rows, summaries, verdict, and custody from retained evidence outside the checkout.
Do not change shared modules, research_conductor.py, or reconciliation files.

## Scenarios

- SCENARIO-V848-AI2SCIENCE-AUDIT-1: Tampering fails before label access. A durable receipt permits only one vault read.
- SCENARIO-V848-AI2SCIENCE-AUDIT-2: Scalar formulas match paired metrics. Both positive intervals are required.
- SCENARIO-V848-AI2SCIENCE-AUDIT-3: Empty policies have undefined conditional risk. Escalation has no fabricated benefit.
- SCENARIO-V848-AI2SCIENCE-AUDIT-4: Every headline reduces from all retained item and arm rows.
- SCENARIO-V848-AI2SCIENCE-AUDIT-5: Missing owned checks fail readiness. Historical failures have no gate authority.
- SCENARIO-V848-AI2SCIENCE-AUDIT-6: Cold replay rejects changed science and metadata without opening the vault.
