# V842 ACL delayed-block self-learning

## REQ-REPORT-9988-1: Authenticated evidence and local isolation

Authenticate Exp9986 admission, Exp9894 summarization prior, and Exp9907 README
prior by pinned SHA256. Authenticate all consumed public sidecars. Keep numerical
helpers local, with direct library imports and zero imports of Exp9987. Preserve
all older milestone files. Use cached generator provenance with no model load.

## REQ-REPORT-9988-2: Causal FR-11 adaptation

Use the admitted STREAM300 order: ten blocks of thirty, balanced by public answer
length, not asserted label balance. Seal each block before reading that block's
TRAIN300 scalars. Fit only on released blocks. Freeze public residual transforms
before feedback. Keep source transforms and calibration temperatures unchanged.
Compare both localized energy, both probability-length, both KAN-CL refit arms,
and both frozen priors. KAN-CL uses independent per-source knot importance and
anchors. Apply a released-training loss rollback guard without claiming held-out
validation. Never deserialize CAL240 or TEST300 labels or annotations.

## REQ-REPORT-9988-3: E2E-020 durable hard exit

Run independent OS children with exit sequence 0/73/0. Hard exit after saving the
sixth block's predictions and before releasing its labels. Resume the pending
release exactly once. Require identical complete state hashes and exact maximum
prediction difference 0.0. Export SHA256-sealed TEST300 scores before any opening.
Recompute every exported score in a cold process without evaluator access.

## REQ-REPORT-9988-4: Non-interfering diagnostics

Measure Counterfactual IPW-OCP (2609.30811), Corrupted-Feedback OCP (2605.20515),
UP-OCP (2602.03168), OLCP (2605.05497), and V842 plus V840–V825 diagnostics.
Use only earlier released feedback to choose each block's shadow parameters.
Check learner state hashes before and after diagnostics. Report cached-feature
proxies and their limits explicitly; confer no conformal or counterfactual
guarantees. Synthetic logging and feedback corruption affect shadows only.

## REQ-REPORT-9988-5: Scoped qualification

Set gate_policy=current_milestone_only_v1. Gate on owned tests and every existing
test importing an owned module, identified using AST imports. Require 100.0%
owned statements with no exclusions, ruff, format, strict direct-import mypy,
spec coverage, recovery, cold replay, adversarial verification, and row lint.
Run `.venv/bin/pytest tests/python -q` once after all gates with a safety limit
of at most 600 seconds. Record every observed failure and timeout in health_run;
never let health results change readiness, scores, or verdicts. Timing is measured
only. Missing or unrun gating checks fail closed.

## REQ-REPORT-9988-6: Unified verifier and artifact contract

The verifier passes iff not timed out, loaded, max_severity <= 0, warning_count
and critical_count are zero, every flag is info, and exit code is 0 or 1.
Test clean -1, info 0, warning 1, and critical 2. Assert exact experiment_id=9988,
task_id=exp9988-acl-shifted-self-learning, and milestone=2026.12.842.
Publish explicit target_model, MODEL_SPECS=[], no_model_load, verifier_is_oracle=false,
closed verdict enum, honest_verdict, rows, per_unit_rows, gate_check_summary,
owned_statement_coverage, acl_online_predictions_ready_score, stream_block_count,
test300_label_access_count=0, e2e020_exit73_resume_max_abs_diff=0.0, and prediction
seal reference. Avoid duplicate top-level measured count aliases. Report a null
held-out efficacy verdict while TEST remains blind; report descriptive stream
warm-start differences separately.

## REQ-REPORT-9988-7: Timing and progress

Start monotonic clocks at runner entry, before numerical imports. Emit flushed
progress at boundaries, every stream block, and before/after subprocesses, with
heartbeats within sixty seconds. Append disjoint measured phase spans, including
fine-grained block prediction, release, fit, and durable-save spans. Emit explicit
task_timestamps and task_clock_reference. Stop measurement by 3300 seconds and
publish within 4800 seconds. Do not gate on measured latency.

## SCENARIO-REPORT-9988-1: Causal blinded recovery

Changing future feedback cannot alter already sealed predictions. A checkpoint
with drifted bytes or request hash is rejected. A real exit73 retains pending
predictions and only previously released labels. Resuming reproduces every score.

## SCENARIO-REPORT-9988-2: Fail-closed qualification

Malformed evidence, forbidden label roles, altered seals, missing verifier
reports, warning/critical flags, nonzero warning counts, and failed checks are
rejected. Repository health failures remain visible without changing gates.
