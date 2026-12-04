# V824 low-dimensional delayed learning (Exp9756)

Additive specification: preserve the existing research-reporting specification and
all prior files. The conductor owns ops and traceability reconciliation.

## REQ-REPORT-9756-BLIND-1

Authenticate pinned Exp9750/9754 and their public online feature references.
Validate TRAIN100, ten ordered five-qid blocks, CAL50 and TEST100, three siblings
per qid. Fit only TRAIN100 with TRAIN-only transforms. Before reading a block's
labels, durably seal all 150 answer-arm predictions for that block. Read only
explicitly permitted evaluator scalars; never decode TEST labels or future block
labels. Seal 300 TEST answer predictions per arm after every block for Exp9757.

### SCENARIO-REPORT-9756-BLIND-1

Poison TEST scalars so full evaluator decoding fails. A label gateway spy proves
TRAIN/CAL initialization and block-specific releases follow durable sealing.
Identity drift, missing inputs, forbidden roles and changed hashes fail closed.

## REQ-REPORT-9756-INDEPENDENT-6

The online experiment owns its Exp9750/9754 input pins, cohort validation and
accept/reject/abstain mapping. It must not import the separately sealed static
experiment: running online learning must preserve the static zero-importer gate.
Validate all 900 unique unit/response IDs, 300 qids, three distinct siblings per
qid, a single static role per qid and exact static split sizes 450/150/300.
Empty answers abstain; nonempty probabilities <=.1 accept and >=.9 reject.

### SCENARIO-REPORT-9756-INDEPENDENT-6

Online cohort and decision helpers belong to the online module, and input pins
retain their exact hashes. Duplicate IDs, siblings, mixed roles, missing rows
and split drift fail closed. Boundary decisions retain their original meanings.
The original static importer test passes without changing its gate or assertions.

## REQ-REPORT-9756-LEARN-2

Carry four small heads and six unchanged Exp9132 learner implementations through
ten blocks. adaptive_raw_energy and donor_raw_energy have five parameters using
columns [0,4,5,6] plus intercept. energy_scale_bias has two parameters over the
frozen initial raw logit; frozen_raw_energy is fixed. Use initial TRAIN ridge .01
binary logloss fitting and CAL temperature grid [.5,1,2,4]. Small-head updates use
original anchored/clipped AdaGrad, three siblings per qid, accepting iff CAL50
logloss does not increase against the current head. Donors are deterministic
TRAIN100 whole-qid cyclic assignments with fixed sibling slots, never future data.
The six original arms retain their original update and CAL guard code, including
the eight-parameter adaptive_linear exception to the 57-column spline baselines.
Coefficients and accumulators continue across blocks; original initial anchors
remain fixed. Record each guard, per-block exact fractions, parameter norms,
pre-release per-qid losses, and blind retention predictions. No TEST efficacy claim.

### SCENARIO-REPORT-9756-LEARN-2

Compare baseline feedback directly with the unchanged learner. Check CAL rejection
rolls back parameters and accumulators, frozen coefficients stay fixed, scale/bias
and raw heads have two/five parameters, and streaming metrics use sealed predictions.

## REQ-REPORT-9756-RECOVERY-3

Persist hash-authenticated atomic JSON plus directory fsync after prediction seals
and each completed block. Run uninterrupted, hard-exit and resume in fresh child
processes. Hard exit 73 during block five after an uncommitted update. Compare
complete final states, parameter float encodings and all predictions bit-exact.
Bind checkpoints to request hashes and reject corrupted or changed requests.

### SCENARIO-REPORT-9756-RECOVERY-3

A real child exits via os._exit, leaves block five sealed and unreleased in its
checkpoint, resumes from disk, and matches the uninterrupted child exactly.

## REQ-REPORT-9756-SHADOW-4

Compute post hoc descriptive traces for 2609.30811, 2602.20151, 2512.09850,
2603.24704, 2604.17984, 2605.20515, 2605.20270 and 2602.13110. Publish exact
proxy formulas and limitations; no paper theorem or full implementation claim.
Full feedback has known propensity one. Shadow state never enters learning,
guards, promotion or readiness and no TEST targets enter shadow calculations.

### SCENARIO-REPORT-9756-SHADOW-4

Shadow evaluation leaves state bytes unchanged, is deterministic, handles empty
acceptance and exposes all eight independent paper tracks and block traces.

## REQ-REPORT-9756-GATES-5

Use current_milestone_only_v1. Require executed owned tests and every pre-existing
importer test, zero pre-existing importers, 100.0 percent owned production statement
coverage with zero exclusions, ruff check/format, strict mypy, spec coverage,
E2E-020 recovery, adversarial verification and strict row consistency lint.
Missing/failed checks fail readiness. Run .venv/bin/pytest tests/python -q once
after gates with a 180s process deadline; preserve every observed error and timeout
in health_run with affects_gate=false. Timing is monotonic measurement only.
Publish the required artifact fields atomically below 10 MB, with MODEL_SPECS=[],
generated_tokens=0 and no_model_load provenance. A positive learning verdict needs
both small adaptive heads to beat frozen and donor on sealed stream logloss;
otherwise report complete_null_v824_lowdim_learning without a TEST claim.

### SCENARIO-REPORT-9756-GATES-5

Tests exercise missing checks, failed checks, coverage gaps, historical health
failures, CLI orchestration, checksum publication and child dispatch. All owned
production statements, including crash paths, run under Coverage.py tracing.

### SCENARIO-REPORT-9756-IMPORTERS

Use the shared Python import inventory for static imports and literal dynamic
imports of owned modules. Ignore artifact paths, comments and unrelated strings;
fail closed on malformed candidate code. Existing consumers still fail the
zero-importer gate and their test files remain in the qualification command.

## Implementation status — 2026-12-03

REQ-REPORT-9756-INDEPENDENT-6 is implemented. The static experiment's original
code/tests and the conductor are byte-preserved; all eighteen pre-existing
online functions and the complete original online test prefix are unchanged.
All 32 static/online tests, fourteen added regression cases included, and all
41 E2E-018/020/021 plus repair-gate checks pass. Both actual importer inventories
are empty. All fifteen real qualification checks pass, with 612/612 statements
across five static/online production files and zero missing/excluded lines.
Strict mypy, Ruff/format, scoped spec tracing and real exit-73 recovery pass.
All 1,016 tests in the 50-module conductor regression subset pass, with two
existing warnings. The bounded repository health run times out at 180 seconds
with no observed failures; global reconciliation retains the existing stale
architecture date and 1,141 missing spec references. No repository-wide test or
coverage pass is claimed.
Receipts: `/tmp/carnot-v824-learning-repair/qualification.json` and
`/tmp/carnot-v824-learning-repair/coverage.json`; final summary:
`/tmp/carnot-v824-learning-repair/validation-summary.json`.

### Subsequent import inventory repair — 2026-12-03

SCENARIO-REPORT-9756-IMPORTERS uses the shared Python AST inventory to distinguish
Exp9757's artifact references from executable imports. The zero-importer gate and
existing consumer test selection remain enforced. All 40 helper/static/online/audit
tests and fifteen real qualification checks pass; combined coverage is 645/645
statements across six production files, with zero missing/excluded lines and real
exit-73 recovery. Original test function ASTs and conductor bytes are preserved.
Fresh receipts: `/tmp/carnot-v824-importer-repair/coverage.json` and
`/tmp/carnot-v824-importer-repair/online-qualification/summary.json`.
The 52-module conductor regression selection passes 1,024 tests, with another
177 E2E/conductor/fix-erasure passes. The full Python health check reaches its
180-second deadline during collection; no repository-wide pass is claimed.
