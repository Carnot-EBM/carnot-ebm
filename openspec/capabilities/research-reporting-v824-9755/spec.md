# V824 prospective static energy seal (Exp9755)

This additive capability preserves the pre-existing research-reporting spec under
the task's non-mutation rule. Ops and traceability reconciliation belong to the conductor.

## REQ-REPORT-9755-BLIND-1

Authenticate Exp9750 and Exp9754 and their public/static sidecars before fitting.
Decode only TRAIN150 and CAL50 response IDs from evaluator_label_reference using
a restricted projection; never deserialize the complete evaluator JSON or access
TEST100 label values. Hashing opaque source bytes establishes custody only.
Validate 300 disjoint qids, three siblings each, and 450/150/300 response roles.

### SCENARIO-REPORT-9755-BLIND-1

Local evaluator fixtures contain deliberately undecodable TEST values. Training
still succeeds; a guarded mmap records exactly 600 permitted value captures.
Changed source hashes, labels, identities, role leakage and missing inputs fail.

## REQ-REPORT-9755-FIT-2

Freeze raw_energy [0,4,5,6] as primary; fit raw_energy_donor,
probability_length [0,1,2,3], combined, combined_donor, prevalence, and secondary
kan_tsl_energy. Use TRAIN-only imputation/scaling, ridge .01, zero initialization,
L-BFGS-B (maxiter 2000, gtol 1e-7, ftol 1e-12), nonempty support, and CAL-only
ascending temperature grid [.5,1,2,4]. Cyclic whole-qid donors preserve siblings
and must actually change labels. Sibling positions are the three sealed public
roster slots per qid, since model-name sets can differ across qids. Persist the
donor assignment in the heads sidecar. Decisions: accept <=.1, reject >=.9, else abstain;
empty answers abstain. Prevalence is the fitted constant intercept.
KAN is an explicitly documented binary adaptation of arXiv:2503.01195 section
4.3: one-dimensional TRAIN raw-energy score, cubic B-spline on a TRAIN-only
standardized scalar with the pre-registered eight-interval grid [-3,3], clipped
extrapolation, jointly trained positive
temperature bounded [.5,4], ridge .01, then the same CAL scaling. No TEST tuning.

### SCENARIO-REPORT-9755-FIT-2

Gradient finite differences validate binary TSL; invalid support or failed
optimization blocks readiness. Controls use only declared feature columns and
donor TRAIN labels. CAL remains original. Every arm has 300 blind predictions.

## REQ-REPORT-9755-SEAL-3

Atomically persist heads and 2100 answer-arm rows; prediction_seal equals SHA256
of exact static_prediction_reference bytes. Cold replay refits from authenticated
sources and reproduces both sidecars bit-exact. No TEST outcomes or efficacy claim.

### SCENARIO-REPORT-9755-SEAL-3

Cold CLI replay reproduces the seal; source, heads, predictions, readiness,
coverage receipts or checksum tampering is rejected.

## REQ-REPORT-9755-GATES-4

Readiness uses current_milestone_only_v1 and executed owned tests, every existing
importer test, zero pre-existing importers, 100.0 percent owned production statement
coverage without exclusions, ruff check/format, strict mypy, spec coverage, cold
replay, adversarial verification and strict row lint. Missing checks fail. Run
the repository Python health suite once after gates with a 180s process safety
limit, preserving logs, all observed errors/failures and timeouts; affects_gate=false.
Report monotonic elapsed phase timings without timing assertions, no model load,
MODEL_SPECS=[], generated_tokens=0, current work receipts, and <10MB primary JSON.

### SCENARIO-REPORT-9755-GATES-4

Fixture tests exercise CLI orchestration, unsuccessful checks and historical
health failures without changing readiness. Publish the required schema atomically.

### SCENARIO-REPORT-9755-IMPORTERS

Inventory Python imports and literal dynamic imports of owned module names.
Artifact filenames, comments and descriptive strings do not create code consumers.
Malformed candidate Python files fail closed. Keep actual consumer tests in the
qualification command and retain the zero-consumer readiness requirement.

## Import inventory implementation status — 2026-12-03

SCENARIO-REPORT-9755-IMPORTERS is implemented by the shared
`python/carnot/testing/code_importers.py` inventory. The static and online gates
now ignore Exp9757's data references while retaining real code consumers.
All 40 helper/static/online/audit tests and all fifteen real qualification checks
pass. Combined coverage is 645/645 statements across both producers, their CLIs,
online shadows and the shared helper, with zero exclusions. All original test
function ASTs and conductor bytes are preserved. Receipts:
`/tmp/carnot-v824-importer-repair/coverage.json` and both qualification summaries.
The full 52-module conductor selection passes 1,024 tests, and 177
E2E/conductor/fix-erasure tests pass. Private E2E-018 passes twelve mutation
controls, terminal validation and outside-checkout replay. The bounded full
health check times out during collection; repository-wide coverage is unverified.
