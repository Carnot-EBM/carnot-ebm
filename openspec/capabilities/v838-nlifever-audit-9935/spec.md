# V838 NLI-FEVER sealed decision audit (Exp9935)

## REQ-NLIFEVER-9935-AUTH
Authenticate pinned Exp9927/9932/9933/9934 identities, custody references,
static and online prediction seals, payload hashes, unique cids and zero TEST
exposure before opening the official-dev TEST300 evaluator. Persist an exclusive
opening receipt before the single byte read. Record authentication < opening
monotonic timestamps and count=1. Crash recovery and cold replay use only the
retained authenticated scalars; never reopen the evaluator. No model inference.

## REQ-NLIFEVER-9935-BOOTSTRAP
Use 10,000 shared paired replacement draws, seed 9927, unit unique TEST300 cid.
Report tie-correct AUROC, Brier, paired percentile CI95 and 300 per-unit rows for
19 static and eight online arms. Positive differences favor treatment for both
endpoints. Primary localized energy versus probability_length_rich scores one
only when BOTH lower bounds exceed zero. Independent generalization uses that
same strict replication gate. Secondary temporal energy uses its matched
temporal probability control; combined and length-only comparisons are diagnostic.
Report all ten frozen transfer heads from nine source regimes, including paired
Summ extrinsic versus FEVER intrinsic transfer. Online contrasts cover all eight
arms against both adaptive probability and frozen FEVER. The online score requires
an eligible localized or Summ-warm localized arm's positive lower CI bound against
adaptive probability. Secondary or online gains alone cannot make verdict positive.

## REQ-NLIFEVER-9935-CAL
Apply authenticated CAL240-frozen FST-CP, HG-CRC, DS-CP, CSA, e-Closure and Lane A
policies without TEST fitting or threshold selection. Primary FST alpha=.10,
delta=.05, n_min=29, q_start=.15. Its certification score depends on CAL certification
only; empirical TEST risk is reported separately even when above alpha. Preserve
undefined conditional error for empty acceptance. HG-CRC reports all evidence
tertiles. DS-CP evaluates frozen candidate sets. CSA reports every frozen crossing
without picking by TEST error. e-Closure reports marginal loss separately from
conditional accepted risk. Disclose protocol/implementation scope differences and
unestablished exchangeability assumptions. All evidence-length slices are descriptive.

## REQ-NLIFEVER-9935-GATES
Owned tests and every AST-discovered test importer gate completion. Require 100.0%
statement coverage of both new implementation files with zero exclusions, ruff,
format, strict mypy, spec coverage, outside-checkout cold replay, independent
adversarial verifier max_severity=0, and strict row consistency. Run checks before
canonical publication. Older E2E-018/021 and the full Python suite run once with a
process timeout after gates; record every failure/timeout in health_run with
affects_gate=false. Timings do not affect scientific scores or verdicts.

## REQ-NLIFEVER-9935-PUBLISH
Pin experiment_id as integer 9935, task_id exp9935-nlifever-decision-audit,
milestone 2026.12.838, gate_policy current_milestone_only_v1, model provenance,
zero generated tokens, methodology, checksums, rows and per_unit_rows. Assert the
exact identity in an owned unit test before publication. A fully checked null is
complete with nlifever_audit_complete_score=1. Positive requires the strict primary
gate. Failed owned gates disqualify. Start execution time at runner entry; retain
append-only, disjoint monotonic phase spans without mtime. Stop measurement by
3300s and reserve verification/publication within the 4800s cap. Replays reject
identity, row, score, input, receipt and log tampering without evaluator IO.

## Scenarios
- SCENARIO-NLIFEVER-9935-TAMPER: Changed seals, duplicate cids, or TEST exposure fail closed.
- SCENARIO-NLIFEVER-9935-NULL: One positive primary endpoint cannot pass the joint gate.
- SCENARIO-NLIFEVER-9935-REPLAY: Retained outcomes reproduce all reductions without vault IO.
