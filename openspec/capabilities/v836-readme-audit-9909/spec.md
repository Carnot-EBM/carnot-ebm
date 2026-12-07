# V836 sealed README decision audit (Exp9909)

## REQ-REPORT-9909-CUSTODY
Authenticate pinned Exp9901/9906/9907/9908 identities, public references, item and
token prediction seals and exposure records before opening evaluator bytes.
Persist an exclusive receipt, monotonic order and exactly one evaluator read.
Retain TEST300 annotations for replay; replay must never reopen the evaluator.
Reject duplicated units, changed seals, invalid spans and nonfinite predictions.

## REQ-REPORT-9909-SCIENCE
Use shared 10,000 paired context bootstrap draws, seed 9901, linear .025/.975
quantiles, tie-correct AUROC and Brier improvement for all 16 static and 6 online
arms. The energy score requires one strictly positive bound and no significant
harm on the other endpoint. Independent replication requires both positive
bounds as specified by Exp9901. Shifted learning compares the two prespecified
adaptive energy arms against matched adaptive probability. No TEST tuning.

## REQ-REPORT-9909-SPANS
Map half-open character spans through UTF-8 offsets. Report per-item and pooled
token/window AUROC, Top-K precision and token coverage F1 for K=1,3,5,10.
Bootstrap the paired within-item token AUROC on 150 hallucinated contexts;
report single-class omissions, never invent an AUROC. Evaluate sealed genuine
token and fixed 8-token-window BH/BY families on all TEST300 answer tokens.
Report empirical FDP separately from an unestablished population guarantee.

## REQ-REPORT-9909-CERT
Apply frozen pure CAL240 FST-CP, CFC-PAC, CiteGuard, e-Closure and Lane A policies.
Primary FST uses n_min=29, delta=.05, q_start=.15 and alpha=.10; score only
nonempty certified accepts with TEST accepted error <=.10. Report empty risk as
undefined. Never reuse TEST labels to set thresholds or refit heads.

## REQ-REPORT-9909-DIAGNOSTICS
Report seven transfer sources, all length tertiles, CONCOR and descriptive CRC,
and exactly 300 paired rows. Category and subcategory annotations absent from
the sealed cohort must be explicitly unavailable, with empty category slices;
never guess a taxonomy from text or span position.

## REQ-REPORT-9909-GATES
Publish exact integer experiment_id=9909, task_id=exp9909-readme-decision-audit,
milestone=2026.12.836. Gates use current_milestone_only_v1, executed owned tests,
zero-exclusion 100% statement coverage, all existing importer tests, ruff,
format, strict mypy, spec coverage, cold replay, adversarial severity zero and
strict row lint. Missing or failed checks disqualify. Positive means every
confirmatory landmark score is one; otherwise qualified results are null.
Record disjoint durable monotonic phases and no-model provenance. Run bounded
historical E2E and full pytest repository health after gates, without gate
influence. Verify candidate before canonical publication; preserve V835 files.

## Scenarios
- SCENARIO-REPORT-9909-SEALS: tampered seals and repeat evaluator opens fail.
- SCENARIO-REPORT-9909-PAIRS: scalar tied-rank bootstrap agrees with vector form.
- SCENARIO-REPORT-9909-UTF8: multibyte spans and tied Top-K retain token order.
- SCENARIO-REPORT-9909-VERDICT: null stays null; absent checks disqualify.
