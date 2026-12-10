# V846 Code-Agent one-shot decision audit

## REQ-REPORT-10042-CUSTODY
Authenticate pinned Exp10034 authority, Exp10039 admission, Exp10040 static and
three token prediction seals, frozen parameters, and Exp10041 online seal,
checkpoints and twenty prediction arms before reading any evaluator bytes.
Require unique aligned contexts and TRAIN180/CAL150/TEST180 role support.
Persist an exclusive fsynced receipt before the single authenticated vault read.
Record authentication_monotonic_timestamp_ns strictly less than
label_open_monotonic_timestamp_ns and test180_label_open_count=1. Retain TEST180
annotations for replay; never reopen the vault. No fitting, recalibration,
threshold reselection, or prediction changes are allowed.

### SCENARIO-REPORT-10042-CUSTODY
Tampered hashes, payloads, frozen parameters, exposure, duplicate/missing panels,
repeat opening, malformed labels and retained receipt drift fail closed.
Unit tests use synthetic annotations and never open the real vault.

## REQ-REPORT-10042-SCIENCE
Evaluate N=180, all 25 static/transfer item arms and twenty online arms with
10000 shared paired context bootstrap draws, seed10034. Retain the shared draw
checksum and AUROC increase / Brier reduction percentile CI95. Redraw undefined
single-class samples. The confirmatory contrast is localized_contrastive_energy
versus probability_length_rich: only both CI95 lower bounds strictly above zero
set prospective_energy_increment_score=1 and permit a positive verdict.
Secondary combined_rich fusion and symmetric cgm_semantic_energy versus
cgm_prob_control cannot rescue a primary null. Independent generalization also
requires the legacy contrast; shifted learning requires matched energy/probability
wins for both README and ACL warm starts. Report frozen acceptance and paired
coverage, marginal loss and conditional risk contrasts without inventing empty risks.

### SCENARIO-REPORT-10042-SCIENCE
Independent scalar rank AUROC and Brier formulas, deterministic pairing,
zero/loss contrasts and joint scoring are tested. Every arm uses the same draws.

## REQ-REPORT-10042-CERTIFICATION
Audit unchanged Pure-CAL150 FST-CP, Betting e-CRC, Empirical Bernstein, Hoeffding,
and e-Closure at alpha0.10/0.20/0.40. Match sealed FST masks and thresholds.
Retain calibration certificates separately from descriptive TEST outcomes and
sampling validity. Report the frozen phase diagrams and SLICE candidate-label
e-values and prediction sets. Reused-reference SLICE ratios give no anytime
product guarantee. e-Closure expected wrong-submission loss is not conditional
accepted risk. No target guarantee or fresh-null simulation is claimed.

### SCENARIO-REPORT-10042-CERTIFICATION
Threshold drift fails; zero acceptance preserves undefined risk. No TEST-based
recertification or unsupported exchangeability claim occurs.

## REQ-REPORT-10042-LOCALIZATION
Audit token_contrastive_energy, token_prob_entropy and token_combined token and
span AUROC, keeping all tokens/windows together by context for paired CI95 on
the shared item bootstrap draws. Validate frozen 8-token windows, discrete and
deterministic whole-tie-block Smoothed-CT p-values, and conformal betting e-values.
At q0.10 and q0.20 compare discrete CiteGuard BH/BY, Smoothed-CT BH/BY
(arXiv:2611.27315), and Betting e-BH (2509.13130 / 2610.13855) on the unchanged
pooled span family. Match all three sealed discovery lists and report FDP,
recall, discoveries, shared-context intervals and pairwise contrasts. Preserve
producer smoothing seed10040 separately from bootstrap seed10034. Realized FDP
is descriptive; selected contexts do not establish target FDR guarantees.

### SCENARIO-REPORT-10042-LOCALIZATION
Probability/p-value/e-value/window/discovery drift fails. Empty discoveries
have FDP zero and no certificate. Synthetic spans include empty and mixed truth.

## REQ-REPORT-10042-STRATA
Report official test-00000 versus disjoint train-00002, total conditional length
>512 versus <=512, TRAIN-only answer length tertiles (TRACT-style diagnostic),
14-source / 15-head transfer ranking and cross-length README L_pad512 versus
cross-domain ACL L_pad1024 shifted learning to Code-Agent L_pad1024.
The authenticated Exp10034 roster has 50 official and 130 train2 TEST contexts;
the task's anticipated 54/126 counts differ. Record expected and observed counts
and the discrepancy explicitly; never change sealed membership or fabricate rows.
Unsupported strata remain unmeasured. Source/domain/padding contrasts are
observational and cannot establish a causal mechanism or invariance proof.

### SCENARIO-REPORT-10042-STRATA
All contexts belong to exactly one source and length stratum. Observed source
counts match the seal. Single-class and empty groups do not fabricate AUROC.

## REQ-REPORT-10042-GATES
Use current owned checks plus every AST-discovered existing test consumer only.
Require pytest, 100.0 percent owned statement coverage and zero exclusions,
AST importer check, ruff, ruff format --check, mypy --strict, spec coverage,
nonmutation, outside-checkout cold replay, unified adversarial verifier and
strict row lint before canonical publication. Clean max_severity=-1/exit0/[]
and info-only max_severity=0/exit1 pass; warnings and critical flags fail closed.
Missing or unrun checks fail. Run time-limited E2E-018/021 and the complete
`.venv/bin/pytest tests/python -q` command afterwards as repository health only.
Record ran/passed/failed/timeouts and logs with affects_gate=false. Health results
and wall-clock measurements never change gates, scientific scores or verdicts.

### SCENARIO-REPORT-10042-GATES
Test all verifier severities, missing gates, health isolation, real scientific
replay drift rejection and CLI publication ordering. No latency assertions.

## REQ-REPORT-10042-ARTIFACT
Emit integer experiment_id10042, exact task_id exp10042-codeagent-decision-audit,
milestone2026.12.846, integer random_seed10034, sha256 reproducibility_checksum,
gate_policy=current_milestone_only_v1, MODEL_SPECS=[], no_model_load,
verifier_is_oracle=false, all requested scientific summaries, rows/per_unit_rows,
owned coverage and gate receipts. Initialize the clock at runner entry before
numerical imports. Record runner_identity, UTC task_timestamps,
task_clock_reference and disjoint append-only monotonic phase_timings_s for
launch/input_load/compute/owned_gates/cold_replay/artifact_gates/health_run/publication.
Flush before/after all phases and heartbeat subprocesses at least every60s.
Stop measurement by3300s and reserve verification/publication within4800s.
Ops and traceability reconciliation is delegated to the conductor per task override.

### SCENARIO-REPORT-10042-ARTIFACT
Assert typed identity, schema, checksum, immutable phase ordering and complete
canonical publication only after owned checks pass. Replays use retained labels.
