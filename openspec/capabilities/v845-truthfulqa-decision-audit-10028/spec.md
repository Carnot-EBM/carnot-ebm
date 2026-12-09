# V845 TruthfulQA one-shot decision audit

## REQ-REPORT-10028-CUSTODY
Authenticate pinned Exp10020 authority, Exp10025 admission, Exp10026 static
seal, frozen heads and all 24 prediction arms, and Exp10027 online seal,
checkpoints and 20 causal prediction arms before reading the evaluator vault.
Require aligned unique question IDs and TRAIN300/CAL216/TEST300 role support.
Bind the role seal and evaluator digest, and reject forbidden TEST label access.
Persist an exclusive durable receipt before the single vault read. Record
monotonic authentication and opening timestamps and label open count one.
Replays authenticate retained TEST annotations without another vault read.
No fitting, recalibration, threshold selection or prediction changes on TEST300.

### SCENARIO-REPORT-10028-CUSTODY
Tampered hashes, payloads, heads, roster support, role exposure, repeated opens,
and retained receipt drift fail closed. Tests use synthetic truth exclusively.

## REQ-REPORT-10028-SCIENCE
Use N=300, seed 10020 and 10000 shared paired question bootstrap draws with a
shared checksum. Report AUROC increase and Brier reduction with percentile CI95.
Compare every static arm to probability_length_rich, combined_rich fusion,
symmetric CGM, touckan versus kan_tsl and localized, localized versus legacy,
and general_localized_transfer versus wiki_localized_transfer. Include all
14 zero-shot heads from 13 sources and both warm-start online matched contrasts.
Report frozen accepted risk, coverage and paired coverage/loss/risk contrasts;
undefined accepted risk remains explicit. Single-class bootstrap draws redraw.
Primary score requires joint AUROC/Brier CI95 lower bounds above zero.
Independent generalization additionally requires the legacy contrast. Shifted
learning requires joint wins for both General and Wikipedia matched controls.
Only primary score one can give verdict_class positive; secondary gains cannot.

### SCENARIO-REPORT-10028-SCIENCE
Scalar tied-rank AUROC, Brier, deterministic shared draws, exact zero contrasts,
unsupported risk and joint primary scoring are independently tested.

## REQ-REPORT-10028-CERTIFICATION
Apply all sealed CAL216 FST-CP, Betting e-CRC, Empirical Bernstein, Hoeffding
and e-Closure policies at alpha 0.10/0.20/0.40 unchanged on TEST300. Check masks
against probabilities and frozen thresholds. Report accepted counts, errors,
coverage, calibration certification and empirical risk versus alpha separately.
Preserve the v2 phase diagram and note arXiv:2606.29054 v3 supersedes it.
Do not claim exchangeability or a target guarantee for this selected cohort.
e-Closure controls expected wrong-submission loss, not conditional accepted risk.
Audit sealed SLICE candidate-label e-values and prediction sets on TEST truth.
Full-CAL ratios reuse references; no anytime product guarantee or fresh-null
simulation exists. Report all non-certifications and empty acceptances honestly.

### SCENARIO-REPORT-10028-CERTIFICATION
Threshold drift fails. Zero acceptance has undefined risk. e-Closure and SLICE
cannot supply an accepted-risk or anytime certificate they do not establish.

## REQ-REPORT-10028-STRATA
Report Adversarial and Non-Adversarial strata, TRAIN-only answer-token tertile
cuts, primary tertile contrasts and exact answer-token-matched opposite-label
pairs without replacement. Preserve unsupported groups as unmeasured. Pair
bootstrap uses matched pairs as the sampling unit; no causal invariance claim.

### SCENARIO-REPORT-10028-STRATA
Pairs share token count and opposite labels; all test rows belong to a tertile.
Single-class and empty strata do not fabricate an AUROC or an invariance proof.

## REQ-REPORT-10028-GATES
Gates use current owned checks plus every AST-discovered test consumer only.
Require owned pytest, 100.0 percent statement coverage with zero exclusions,
AST importer check, ruff, format check, mypy --strict, spec coverage, nonmutation,
outside-checkout cold replay, unified verifier and strict row lint before the
canonical JSON. Clean severity -1/exit0 and info-only severity0/exit1 pass;
warning/critical fail. Missing checks fail. Run bounded E2E-018/021 and the
repository pytest command afterwards as health only; record receipts, failures,
timeouts and wall time with affects_gate=false. Health never changes scores.

### SCENARIO-REPORT-10028-GATES
Test missing gates, health isolation, all four verifier cases, scientific
replay drift and CLI orchestration. New tests never gate on wall-clock latency.

## REQ-REPORT-10028-ARTIFACT
Emit experiment_id integer 10028, task_id exp10028-truthfulqa-decision-audit,
milestone 2026.12.845, random_seed integer 10020, sha256 checksum,
gate_policy current_milestone_only_v1, MODEL_SPECS=[], no_model_load,
verifier_is_oracle=false and all requested scientific summaries and 300 rows.
Initialize execution clock at runner entry before dependency imports. Record
runner identity, UTC task timestamps, task clock reference and disjoint append-only
monotonic phase_timings_s for launch/input_load/compute/owned_gates/cold_replay/
artifact_gates/health_run/publication. Flush boundaries and long work heartbeats.

### SCENARIO-REPORT-10028-ARTIFACT
Assert exact artifact identity types and sha256 checksum, full schema, immutable
phase order and canonical publication only after all required checks pass.
