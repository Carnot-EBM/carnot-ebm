# GSM-Plus sealed decision audit (Exp9883, V834)

## REQ-REPORT-9883-SEALS: Authenticate before one TEST300 opening
Authenticate pinned Exp9875/9880/9881/9882, public protocol, prediction seals,
heads, checkpoints and admitted features before evaluator IO. Require 300 unique
seed-question families, all 14 static and 6 online arms, exact identity joins,
and no TEST300 exposure in upstream access receipts. TRAIN450/CAL150 access is
permitted upstream and must not be confused with TEST300 access. Persist an
exclusive durable receipt before reading the read-only 0444 vault exactly once.
Require authentication_monotonic_timestamp_ns < label_open_monotonic_timestamp_ns.
Replays/restarts use authenticated retained TEST300 scalars only; never reopen.

### SCENARIO-REPORT-9883-SEALS
Tampering, duplicate identities, invalid predictions, exposed TEST300, policy
mask drift and second openings fail closed. Synthetic fixtures never open the
real vault. No model loading, inference, refitting or TEST-based choice occurs.

## REQ-REPORT-9883-SCIENCE: Freeze honest shared paired comparisons
Use 10,000 paired replacement draws, seed 9875, N=300 independent seed families,
linear quantiles .025/.975; redraw single-class draws with the same RNG stream.
Share the exact draw matrix across all static/transfer/online comparisons.
Prospective energy increment requires AUROC lower>0 and Brier improvement
lower>=0 against fair probability_length_rich and legacy_raw_energy,
length_only, energy_donor. Independent generalization additionally requires
strictly positive fair AUROC and Brier lower bounds, nonempty acceptance in
both primary arms, primary accepted risk <= control, balanced 150/150 support,
and strictly positive donor AUROC/Brier bounds, as in the passed V833 audit.
Online shifted signal requires strictly positive AUROC/Brier lower bounds for
adaptive_localized_energy versus adaptive_probability_length_rich. Online,
transfer and certification outcomes cannot rescue a failed static primary.
Publish all integer operands, explicit primary-bound booleans and all 300 rows.

### SCENARIO-REPORT-9883-SCIENCE
An independent scalar tied-score bootstrap agrees. Zero bounds and undefined
accepted risk fail strict primary bounds. Auxiliary wins preserve honest nulls.

## REQ-REPORT-9883-CERT: Apply sealed lanes with distinct risk scopes
Apply Lane A SAFER CP, SCoRE and SCRC and Lane B Minimum-Support Pure-CAL150
OOF-Quantile FST-CP (per-arm and family-adjusted delta=.05/(14*3)) and 2610.35821
e-Closure at alpha=.1/.2/.4. Verify masks against sealed per-unit masks. The
FST score uses the fixed localized arm's family-adjusted alpha=.1 certificate,
nonempty TEST acceptance and empirical accepted error<=.1. Retain n_min,
q_start, realized CAL support, first-failure sequence and unadjusted results.
Keep conditional accepted-risk certificates separate from marginal expected
wrong-submission loss. Balanced sampling does not establish iid/exchangeability.

### SCENARIO-REPORT-9883-CERT
Empty acceptance is undefined; pure-CAL reuse fails; e-Closure cannot satisfy
FST conditional certification. Report baseline CRC alongside e-Closure.

## REQ-REPORT-9883-DIAGNOSTICS: Retain descriptive slices without tuning
Report five perturbation strata, stable answer-length tertiles, CoLD raw versus
TRAIN450-only OLS length residuals (frozen before label IO), admitted PACR
confidence slopes, five-source PRMBench/FEVER/QA/dialogue/general contrasts,
CCT 2609.10737 unlabeled adaptive-minus-frozen transfer offset, and descriptive
2606.29054 CRC feasibility. Report proxy scope and never claim reproductions.

### SCENARIO-REPORT-9883-DIAGNOSTICS
Slices cover all 300 units. Residualizer uses TRAIN450 predictions/length only;
TEST labels cannot change coefficients, strata or learner state.

## REQ-REPORT-9883-GATES: Qualify current code and publish once
Before canonical publication require owned pytest plus every AST test importer,
100.0% owned statement coverage with zero exclusions, ruff check/format,
mypy --strict, spec coverage, nonmutation, outside-checkout cold replay,
adversarial_verify --json max_severity=0, strict verdict-row lint, and owned
assertions for milestone 2026.12.834, exact task_id exp9883-gsmplus-decision-audit
and integer experiment_id 9883. gate_policy=current_milestone_only_v1.
Failed/missing owned checks disqualify. Complete positive iff independent score
is 1; otherwise complete null with gsmplus_audit_complete_score=1. Run bounded
post-gate `.venv/bin/pytest tests/python -q` and historical E2E-018/021 once,
record failures/timeouts/logs/wall_time_s with affects_gate=false. Health never
changes gates or science. Timings are measurements only. Flush every boundary,
subprocess and 2,500 bootstrap draws; stop measurement by 3300s and finish in
4800s. Only new V834-owned files/evidence; ops reconciliation is conductor-owned.

### SCENARIO-REPORT-9883-GATES
Cold replay rejects rehashed science, score, identity, custody or log drift.
Health failure cannot affect readiness. All publication checks precede the
canonical JSON; replay never touches evaluator bytes.
