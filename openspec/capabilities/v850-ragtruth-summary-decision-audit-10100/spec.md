# V850 Summary decision audit

## REQ-V850-SUMM-AUDIT-1
Authenticate pinned Exp10090, Exp10097, Exp10098, and Exp10099 receipts before vault access.
Check static, token, conformal, and online seals. Decode public fields without TEST annotations.
Create an exclusive durable receipt before the single vault read. Retain only TEST180 annotations.
Replay retained annotations without reopening the evaluator vault.

### SCENARIO-V850-SUMM-AUDIT-1
Reject changed seals, missing arms, exposed labels, invalid truth, and repeated vault access.
Require authentication time before opening time. Require 180 unique TEST items.

## REQ-V850-SUMM-AUDIT-2
Use 10000 paired question draws with seed 10090. Use artifact seed 10100.
Compare localized_contrastive_energy against probability_length_rich for the primary test.
Report AUROC, Brier, accepted coverage, and accepted risk.
Apply Holm-Bonferroni to all item endpoint tests, including the primary test.
Require positive primary intervals and adjusted rejection for both primary endpoints.
Secondary results cannot change a null primary verdict.

### SCENARIO-V850-SUMM-AUDIT-2
Check tied ranks, paired draws, bootstrap signs, and Holm adjustment with independent calculations.
Keep unsupported strata unmeasured. Do not invent accepted risk for empty acceptance sets.

## REQ-V850-SUMM-AUDIT-3
Report frozen conformal frontiers at alpha 0.1, 0.2, and 0.4.
Include SCoRE, SCOPE, Severity-CTRC, CFC-PAC, CAELUM, SCRC-I, BB-CRC, and BCEA.
Include e-CRC, Kotte floors, SLICE, and Pure-CAL150 FST-CP.
Separate SCOPE judge error from hallucination loss. Report normalized severity loss for SCoRE.
Keep target certificates false. State which paper methods use diagnostic adaptations.

### SCENARIO-V850-SUMM-AUDIT-3
Recompute every frozen acceptance mask. Reject policy drift. Keep per-item loss evidence.

## REQ-V850-SUMM-AUDIT-4
Report combined_rich and CGM replication contrasts, severity strata, and 17 transfer sources.
Compare four token arms. Use critical attribution against each other arm.
Keep each context intact for token and span bootstrap intervals.
Report e-BH, Smoothed-CT, and CiteGuard at q 0.1 and 0.2.
Report shifted learning contrasts from Data2txt C2 and HaluEval C0 priors.
Compare transfer groups Data2txt C2, HaluEval/summ C0, and Wiki C3.
State runtime and domain confounding. Do not claim causal transfer effects.

### SCENARIO-V850-SUMM-AUDIT-4
Check paired item contributions, human spans, severity weights, source counts, and online controls.
Keep critical attribution marked as a frozen proxy. Do not claim measured counterfactual token effects.

## REQ-V850-SUMM-AUDIT-5
Gate owned files and tests that import them. Use AST import inspection.
Require passing pytest, Ruff, strict mypy, spec coverage, and 100.0% owned statement coverage.
Require outside-checkout replay, adversarial verification, and row consistency checks.
Run repository pytest after gates with a limit of 180 seconds.
Record every reported health failure and timeout. Health results never change gates or verdicts.
Test unified verifier severities -1, 0, 1, and 2.

### SCENARIO-V850-SUMM-AUDIT-5
Reject missing gates and incomplete coverage. Keep health failures outside readiness scores.

## REQ-V850-SUMM-AUDIT-6
Emit exact task, experiment, milestone, integer seed, and SHA256 science checksum.
Emit gate_policy current_milestone_only_v1 and verifier_is_oracle false.
Load no model. Generate zero tokens. Keep upstream generator provenance.
Initialize phase timings at runner entry. Flush progress at phase boundaries and every 45 seconds.
Stop measurement before 3300 seconds. Report timing without performance assertions.
Keep primary JSON below 10000000 bytes. Bind detailed sidecars by SHA256.

### SCENARIO-V850-SUMM-AUDIT-6
Recompute science and verdict from retained evidence outside the checkout.
Reject changed evidence, code, rows, verdicts, and oversized primary JSON.
