# Exp9757 prospective decision audit — V824

Additive requirements under research-reporting. Existing files remain immutable;
the conductor owns shared spec, ops and traceability reconciliation.

## REQ-REPORT-9757-SEAL-1
Authenticate pinned Exp9750/9754/9755/9756 bytes, static predictions and fitted
heads, stream predictions and all retention snapshots before opening evaluator
labels. A mismatch fails closed without any label read. Open labels exactly once
per invocation, after authentication, and forbid re-opening an existing audit.

### SCENARIO-REPORT-9757-SEAL-1
Local fixtures corrupt each seal, reference or pin; an evaluator read spy stays
empty. Successful opening binds binary labels to all 300 unique TEST answers.

## REQ-REPORT-9757-STATIC-2
Keep primary raw_energy [0,4,5,6] and both probability_length/raw_energy_donor
controls frozen. Use 10,000 paired whole-qid bootstrap draws, seed 8249757,
percentile tails .025/.975; all three siblings travel together. Report AUROC,
Brier, exact Murphy reliability/resolution/uncertainty by unique forecast value,
half-coverage error with reranking in every draw, and p(error)<=.1 accepted risk.
Require both Brier improvement lower bounds >0 and defined accepted risk no
higher than either control. Undefined accepted risk fails the primary gate.
All seven arms and QA/Data2txt/Summary slices are descriptive; kan_tsl_energy
(2503.01195) is secondary and cannot change primary success.

### SCENARIO-REPORT-9757-STATIC-2
Fixtures verify deterministic cluster bootstrap against direct qid resampling,
Murphy reconstruction, ties/absent classes/empty acceptance, task slices and
primary success/failure. Hashed 300-answer rows reconstruct 100 qid aggregates.

## REQ-REPORT-9757-LEARN-3
Evaluate all ten frozen Exp9756 arms at each of ten TEST100 retention snapshots;
block nine is the predeclared final endpoint, never select a block using TEST.
Compare both adaptive low-dimensional arms against frozen_raw_energy and
donor_raw_energy with paired qid Brier bounds. CAL guard passes iff at least one
of 50 attempted updates is accepted, accepted candidates do not increase their
stated CAL logloss, and final CAL loss does not exceed initial. Preserve exact
CAL update acceptance fractions and each block's original guard semantics.
Legacy signal uses original frozen_spline/donor_label_spline controls. Both
low-dimensional and legacy signals require positive bounds against both controls.
Repeated TEST snapshots are descriptive, never independent sample replication.

### SCENARIO-REPORT-9757-LEARN-3
Fixtures cover CAL rejection and improvement, every snapshot, frozen/donor
comparisons, positive and null learning signals without wall-clock assertions.

## REQ-REPORT-9757-GATES-4
Use current_milestone_only_v1. Require executed owned pytest and all pre-existing
importers, zero pre-existing importers, 100.0% owned production statements with
zero exclusions, ruff check/format, strict mypy, spec coverage, row reconstruction,
seal authentication, adversarial verification and strict verdict row consistency.
Missing checks fail. Independent generalization additionally requires independent
cohort provenance and primary success. Run the full Python suite once after
current checks with a 180s process timeout; record every observed failure and
timeout as health_run, affects_gate=false. Historical results cannot change any
score. Emit monotonic phase timings, flushed progress/60s subprocess heartbeats,
hashed answer sidecars, current-work receipts, zero generated tokens, MODEL_SPECS=[],
no_model_load provenance, required schema and atomic primary JSON under 10MB.

### SCENARIO-REPORT-9757-GATES-4
Exercise CLI publication with local fixtures, missing/failed current checks,
coverage gaps, immutable existing output and bounded historical health failure.
Every new production statement runs under coverage without exclusions.

## REQ-REPORT-9757-SHADOW-5
Record non-interfering descriptive shadows for 2609.30811, 2602.20151,
2512.09850, 2603.24704, 2604.17984, 2605.20515, 2605.20270, 2602.13110.
Preserve producer proxy formulas and limitations; no paper implementation or
formal coverage claim. Deferred leads 2602.18671, 2606.08158, 2605.03971,
2604.15945, 2507.07731 remain unimplemented and cannot affect promotion.

### SCENARIO-REPORT-9757-SHADOW-5
Shadow and lead recording leaves sealed predictions and every primary gate
unchanged; all supplied identifiers and explicit limitations remain visible.
