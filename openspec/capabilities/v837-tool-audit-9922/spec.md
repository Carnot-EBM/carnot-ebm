# V837 Tool Decision Audit (Exp9922)

Status: implemented; publication requires the owned verification gates below.

## REQ-REPORT-9922-SEALS
Authenticate pinned Exp9914/9919/9920/9921 artifacts, item/token/online payloads,
head hashes and exposure receipts before one exclusive durable TEST300 annotation
opening. Retained annotations permit replay without reopening the source vault.
Require 17 item arms, four symmetric temporal token heads and seven online arms.

## REQ-REPORT-9922-SCIENCE
Evaluate all 300 paired items with 10,000 shared document bootstrap draws,
seed 9914, tie-correct AUROC and positive-oriented Brier improvement. Compare
all static arms to probability_length_rich and online arms to
adaptive_probability_length_rich. Independent generalization requires both
primary item intervals strictly positive. Energy increment requires a positive
primary endpoint with no significant harm on the other. Online success uses
adaptive_localized_energy or adaptive_kan_cl_refit against the matched control.
The operator seed overrides the copied nested protocol seed 9901; disclose it.

## REQ-REPORT-9922-SPANS
Evaluate all 150 hallucinated items using UTF-8 gold-span overlap, within-item
token and fixed-eight-token-window AUROC and top-K span precision and token
coverage F1 for K=1,3,5,10. Compare temporal energy to temporal probability,
combined and two-feature legacy heads using paired context bootstrap draws.
Report single-class omissions, pooled and within-document BH/e-BH discoveries
and actual false discovery proportions. No token independence is assumed.

## REQ-REPORT-9922-CERT
Apply only Exp9920 frozen Pure-CAL240 FST-CP, DS-CP, CFC-PAC, CiteGuard,
e-Closure and Lane A policies. Primary FST alpha=.10, q_start=.15, n_min=29.
Report nonempty accepted risk, set coverage, marginal loss and discovery FDP
separately; disclose unestablished sampling assumptions and adaptation scope.

## REQ-REPORT-9922-SLICES
Retain taxonomy and tool_type from the sole opening. Report all three
categories, six subcategories, seven named tool types, any additional observed
tool types, and three length tertiles, including empty/single-class slices.
Provide 300 identical rows/per_unit_rows and nine transfer arms from eight
sources, including README and Summ. Slices are descriptive only.

## REQ-REPORT-9922-GATES
Identity is integer experiment_id=9922, task_id=exp9922-tool-decision-audit,
milestone=2026.12.837. Use current_milestone_only_v1. Gate on owned tests,
AST importers, 100% statements with zero exclusions, ruff, format, strict mypy,
spec coverage, cold replay, zero-severity adversarial guard and strict row lint.
A positive verdict requires a measured preregistered primary item, span or
online contrast with CI95 strictly above zero; calibration alone cannot upgrade
null. Failed or absent owned checks disqualify. Run bounded historical E2E and
repository health after gates, recording all failures/timeouts without affecting
scores. Record durable UTC and disjoint monotonic phases. No model load.

## Scenarios
- SCENARIO-REPORT-9922-SEALS: reject tampered seals, exposure, duplicate or
  unmatched panels, second source opening, and retained-annotation drift.
- SCENARIO-REPORT-9922-SCIENCE: scalar reference agrees with shared paired
  bootstrap estimates; zero-touching intervals remain null.
- SCENARIO-REPORT-9922-UTF8: non-ASCII character spans map to overlapping bytes,
  tied windows retain answer order and empirical FDP counts false discoveries.
- SCENARIO-REPORT-9922-GATES: exact identity tested before publication;
  missing gates disqualify and unhealthy historical suites do not change verdict.
