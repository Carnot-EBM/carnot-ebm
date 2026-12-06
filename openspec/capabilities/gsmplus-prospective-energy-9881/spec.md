# V834 GSM-Plus prospective calibrated energy heads (Exp9881)

## REQ-REPORT-9881-AUTH — Authenticate operands and isolate outcomes

Authenticate pinned Exp9874, Exp9875 and Exp9880 authorities, the admitted
static_view.json, the public role/protocol seals and all five retained source
head authorities (9868, 9838, 9825, 9812, 9799). Validate ordered unique
TRAIN450/CAL150/TEST300 identities, independent seed questions, feature schema,
model provenance and label-free admission. Never decode TEST300 labels.
Authenticate the evaluator vault as opaque bytes; release only requested
TRAIN450 or CAL150 binary scalar labels. Reject forbidden roles and aliases.

## REQ-REPORT-9881-FIT — Fit fourteen portable prospective arms

Fit eight TRAIN450 ridge-logloss heads using identical optimization budgets:
localized_contrastive_energy (primary), probability_length_rich (control),
combined_rich, kan_tsl_energy, svgp_kan_energy, legacy_raw_energy, length_only
and energy_donor. Describe the spline and sparse GP adaptations honestly.
Retain six zero-shot heads from five sources: PRMBench localized and combined,
plus FEVER, QA, dialogue and general localized. Preserve Lane A transfer
parameters and source calibration exactly. Never load or update generator weights.

## REQ-REPORT-9881-PURE — Freeze TRAIN-only OOF choices before CAL

Use five folds balanced within TRAIN label and perturbation type, with 360 fit
and 90 validation items. Refit all transforms and dependent heads within folds.
Select temperatures from [0.5, 1, 2, 4] by pooled OOF logloss, ascending ties.
Before CAL access freeze per-alpha support plans and score quantiles:
n_min=ceil(log(delta)/log(1-alpha));
q_start=max(.25,ceil(((n_min+5)/150)/.05)*.05).
Use .05 increments through .90 and retain the first tied threshold.
Recompute plans at family delta=.05/(14*3), with no within-sequence divisor.

## REQ-REPORT-9881-CERT — Keep risk meanings and limitations distinct

Lane A reports CAL150-temperature SAFER CP with Bonferroni-101, SCoRE Eq4.1
marginal betting e-values and Hoeffding SCRC at alpha [.1,.2,.4]; CAL reuse
is descriptive. Lane B uses only frozen TRAIN450 OOF temperatures and sequences.
Minimum-Support FST-CP tests ascending cuts and stops at the first failure,
including empty support; no CAL repair or skipping. Report per-arm/alpha and
family-adjusted conditional accepted-risk bounds separately. OOF support targets
do not guarantee realized CAL support. Pure-CAL150 Bai/Ramdas e-closure controls
marginal wrong-submission loss under finite exchangeability, without a CP slack
claim. Conformal Thinking dual-threshold summaries are static diagnostics,
not measured adaptive reasoning or compute savings. State sampling assumptions.

## REQ-REPORT-9881-SEAL — Seal outcome-free predictions before evaluation

Seal fitted_heads.json, full_predictions.json for all 900 items,
test300_predictions.json and test_predictions_seal.json with SHA256 references.
Cold replay reauthenticates operands and refits, rejecting rehashed claim drift.
Artifact identity is integer experiment_id=9881,
task_id=exp9881-gsmplus-prospective-energy, milestone=2026.12.834.
All artifacts reporting readiness use gate_policy=current_milestone_only_v1.

## REQ-REPORT-9881-GATES — Qualify owned work and record bounded health

Require actual owned/importer pytest, 100% statements with zero exclusions,
ruff, format, strict mypy, spec references, AST importer inventory,
outside-checkout cold replay, adversarial verifier severity zero and strict
verdict-row lint before canonical publication. Missing checks fail closed.
Run the repository Python suite once as bounded post-gate health, recording
commands, failures, timeouts and duration with affects_gate=false. Timing is
measurement only, except process safety deadlines. Print flushed progress at
phase boundaries, subprocess boundaries and at least every 60 seconds of work.

SCENARIO-REPORT-9881: authenticated real fits and both certification lanes replay;
negative tests reject role violations, drift, failed fits, skipped first failures,
missing checks and rehashed scientific mutations. Documentation reconciliation
is delegated to the conductor by the task's stop-when-done instruction.
