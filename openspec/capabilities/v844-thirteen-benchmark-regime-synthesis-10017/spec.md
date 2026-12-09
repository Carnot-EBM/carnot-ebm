# V844 thirteen benchmark regime synthesis (Exp10017)

## REQ-REPORT-10017-1: fixed authenticated inputs
Authenticate Exp10006 and its twelve sealed audit references, plus a captured
SHA256 of Exp10014, before reading aggregate metrics. Use all thirteen benchmarks
and all 3,800 sealed TEST items. Keep the eleven L_pad=512 cohorts (N=3,200)
and two L_pad=1024 cohorts (N=600). Never access item rows, evaluator vaults,
labels or spans; never load inference weights, fit models or select thresholds.
Keep Exp9963 and all shared Python modules unchanged.

## REQ-REPORT-10017-2: directional meta-analysis and regimes
Reuse the read-only Exp9963 DerSimonian-Laird calculation on primary paired
AUROC(energy)-AUROC(control) and Brier(control)-Brier(energy) contrasts. Report
point, CI95, tau2, I2, Q, weights and interval-derived variances for all thirteen,
each leave-one-out pool, and all semantic and length strata. Semantic groups
are fixed: dialogue/summarization/ACL/Wikipedia are grounded long-form synthesis;
QA/FEVER/README/tool-output/NLI-FEVER are grounded QA/fact/contradiction;
PRMBench/GSM-Plus/MMLU-Pro are step/expert reasoning; general is open-domain.
The interpretation is Mycelium-inspired, not a replication. Report dependent
HaluEval, FEVER and lettucedetect family caveats; do not infer independence.

## REQ-REPORT-10017-3: configuration and length diagnostics
Separate L_pad=512 k=11 and L_pad=1024 k=2. Report per-arm alpha 0.10 accepted
coverage and empirical accepted risk where FST-CP aggregates exist, and the
sample-weighted coverage difference between regimes. Acceptance coverage is not
prediction-set coverage. arXiv:2608.01460 motivates a descriptive configuration
shift diagnostic only: changed domain, calibration size and cohort prevent a
causal padding effect or proof of conformal validity. Retain all thirteen cohort rows. Use available audited length_only TEST AUROCs
as explicitly named calibrated answer-length rank proxies for the TRACT-style
ecological Pearson diagnostic against energy AUROC increment. The first four
audits do not report length-only metrics: preserve their null cells, report
available-case k=9 correlation, and leave the full-roster correlation undefined. Do not mislabel these proxies as raw answer-length AUROC. Preserve
any raw answer_len_auroc already reported separately; never reopen labels to
fill missing raw diagnostics. Constant inputs yield undefined correlation.

## REQ-REPORT-10017-4: complete secondary and transfer evidence
Retain all available touckan_energy Pure-CAL240 alpha=0.10 FST-CP evidence,
all cgm_semantic_energy versus cgm_prob_control contrasts (including their pooled
AUROC/Brier deltas), and all applicable
token_contrastive_energy versus token_prob_entropy context contrasts. Pool
comparable within-context token/span AUROC contrasts across all three measured
corpora; retain incompatible temporal variants separately rather than dropping
them or treating them as exact comparators. Count every available touckan
alpha=0.10 certificate, including failures. Retain
three explicit README/ACL/Wikipedia span rows. Copy sealed discrete CiteGuard
and Smoothed Conformal Testing (arXiv:2611.27315) aggregates when available;
missing smoothed measurements remain null with a reason, never reconstructed
from labels. Copy assumptions, seeds and deviations. No new target guarantee.
Preserve every directed transfer variant in a thirteen by thirteen matrix;
missing cells stay empty, reverse edges are never invented. Retain all online
contrasts and group matched energy/probability and shifted frozen-prior contrasts.

## REQ-REPORT-10017-5: gates, identity and publication
Require integer experiment_id=10017, integer random_seed=10017,
task_id=exp10017-thirteen-benchmark-regime-synthesis, milestone=2026.12.844,
and a SHA256 reproducibility checksum of deterministic science. Emit thirteen
rows and identical per_unit_rows. Positive requires both overall pooled CI95
lower bounds strictly above zero. All other qualified scientific outcomes are
honest nulls; incomplete owned checks disqualify. Every readiness score uses
gate_policy=current_milestone_only_v1. Historical failures cannot affect scores.
Require owned pytest and AST-discovered importing tests, exact 100.0 percent
owned statement coverage (zero missing/excluded), ruff, format, strict mypy,
spec coverage, outside-checkout cold replay, unified adversarial verification,
and strict verdict-row lint before canonical publication. Unified verification
accepts loaded clean/info-only reports with zero warning/critical flags and
max_severity<=0; malformed evidence, warnings, criticals, crashes and timeouts fail.
Run the complete Python suite once as time-limited post-gate health; preserve
ran/passed/failed/timeouts, captured outputs, observed failures and wall_time_s,
with affects_gate=false. Timings are measurements, never outcome assertions.
Start the clock at runner entry. Emit top-level phase_timings_s as a dictionary
of disjoint append-only monotonic spans for launch/input_load/compute/owned_gates/
cold_replay/artifact_gates/health_run/publication, plus UTC task_timestamps,
task_clock_reference and runner_identity. End measurement by 3300s and supervise
all children with deadlines and flushed progress before/after and at least every
60 seconds. Publish canonical JSON only after all owned and artifact gates pass.

## Scenarios
- SCENARIO-REPORT-10017-1: audit or contract byte drift and schema drift fail closed.
- SCENARIO-REPORT-10017-2: analytic DL pools, exact stratification, all omissions,
  every secondary audit, missing span measurements and all transfer variants agree.
- SCENARIO-REPORT-10017-3: clean/info pass; warning/critical/malformed/timeout fail.
- SCENARIO-REPORT-10017-4: private CLI and outside-checkout replay succeed; changed
  identity, science, checksum, phase structure or gate evidence fails replay.
- SCENARIO-REPORT-10017-5: health failures/timeouts cannot change a ready null;
  missing or failed owned checks and incomplete coverage disqualify.

## Verification
The owned test file traces each check to these requirements. Reuse unchanged
statistical helpers without claiming coverage for their historical source code.
Applicable end-to-end checks are the real CLI, outside-checkout replay, adversarial
verification and row lint. Historical E2E-018/E2E-021 are health only. Ops and
traceability reconciliation are delegated to the conductor by the operator.
