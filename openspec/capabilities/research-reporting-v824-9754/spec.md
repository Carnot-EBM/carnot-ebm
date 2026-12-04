# V824 RAGTruth admission (Exp9754)

This new capability extends research-reporting without changing existing files.
The operator's non-mutation rule takes precedence over appending to the shared spec.

## REQ-REPORT-9754-AUTH

Authenticate pinned Exp9750 and Exp9751–9753 bytes, readiness, independent
cohort authority, zero spot-check differences, and matching qualified pad1024
runtime and execution mode. Authenticate public roster, work, feature, runtime,
and vector references. Never open evaluator labels. Reject annotation fields,
nonfinite features, missing/duplicate answers, task/role/text/token/hash drift.
Require exactly 300 qids / 900 answers, QA140/Data2txt80/Summary80, three
siblings per qid, and the sealed static and online partitions.

## SCENARIO-REPORT-9754-AUTH

Local sealed fixtures admit all slots. Corrupt pins, roles, task types, text,
features, raw manifests and nested labels fail closed. An evaluator path that
cannot be opened never prevents public-only admission.

## REQ-REPORT-9754-RAW

Cold-recompute Exp9126's exact seven features for all designated first-ten-qid
answers in each shard, 90 complete archived answer matrices in total. Verify
raw file and per-token vector hashes, alignment, vocabulary, and feature
maximum absolute difference <=1e-6. Preserve per-answer recompute receipts.

## SCENARIO-REPORT-9754-RAW

Independent tiny-vocabulary fixtures exercise chunk boundaries and spill.
Missing, duplicate, wrong-shape, nonfinite, mismatched-token and mismatched
feature vectors fail. Recompute every designated answer, never a sample of 90.

## REQ-REPORT-9754-VIEWS

Publish separate hashed static TRAIN150/CAL50/TEST100 and online
TRAIN100/ten five-qid streams/CAL50/TEST100 tables. Fit median, population
mean and standard deviation on each view's training answers only. Online
standardized values clip to the initial TRAIN100 range, following Exp9132.
Retain public identity, task type, role and question/answer hashes.

## SCENARIO-REPORT-9754-VIEWS

Held-out perturbations cannot change fitted state. All 900 rows remain in
both tables; static and online training sets differ and CAL/TEST sets agree.

## REQ-REPORT-9754-GATES

Readiness uses current_milestone_only_v1, nonempty passing owned tests,
every existing test importing owned code, zero pre-existing importers,
100.0 percent owned statement coverage without exclusions, Ruff check/format,
strict mypy, spec coverage, artifact QA and cold replay. Missing or unrun checks
fail. Wall-clock measurements never affect gates. Run the repository Python
suite once with a 180-second process deadline after gates and preserve its
failures/timeouts as health_run with affects_gate=false. Publish complete
positive/null atomically under 10 MB with all required provenance fields,
zero model invocations, monotonic phase boundaries and flushed progress.

## SCENARIO-REPORT-9754-GATES

Failed coverage, omitted gates and code/sidecar tampering fail readiness.
Historical failures and timeouts do not affect it. CLI and replay work with
private outputs, invalid dates fail, and publication seals canonical bytes.
