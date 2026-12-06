# V835 summarization admission (Exp9893)

## REQ-REPORT-9893-AUTH
Authenticate the pinned Exp9888 authority and Exp9890, Exp9891, Exp9892
artifacts, public seals, feature tables, runtime receipts and all 90 raw
conditional/unconditional float32 NPY pairs by SHA256. Verify exact integer
experiment IDs, tasks, milestone 2026.12.835, model provenance, pad512 GPU1
configuration and sealed role chronology. Never open or hash an evaluator
label file, including through a symlink. Reject annotation fields in features.

## REQ-REPORT-9893-RAW
Use the independent V834 cold reducer, never the summarization collector,
to recompute full-vocabulary float64 NLL, entropy, marginal M_t, spill D_t,
conditional-minus-unconditional context potentials and frozen feature vectors.
Independently reproduce tail spans, confidence slopes, Delta-PRM and CONCOR
Contrastive Grounding Margin; require max_abs_recompute_diff <= 1e-12.
Validate every item's feature schema and internal arithmetic, including items
without archived raw logits. Reject NaN, infinity, malformed tokens and drift.
Tail spans use final ceil(T/4) tokens with spill edges wholly inside the span.
Preserve an explicit unmeasured sentence-span lift schema: the sealed inputs
contain no token-to-sentence alignment. Do not invent sentence measurements.

## REQ-REPORT-9893-VIEWS
Require 900 unique item IDs, source document IDs and normalized document hashes;
450 TRAIN450, 150 CAL150, 300 TEST300 and 300 items per summary-length tertile.
Publish hashed feature-only full and static views and STREAM450 sorted by
(answer_token_count, selection_order), in 15 causal blocks of 30. Fit blocks
must precede prediction blocks; label release follows prediction of each block.
No training, inference, calibration, evaluator access or efficacy claim occurs.

## REQ-REPORT-9893-GATES
Use gate_policy=current_milestone_only_v1. Require owned tests plus every AST
identified test importer, 100.0 percent statement coverage with zero excluded
lines, ruff check/format, mypy --strict, spec coverage, outside-checkout cold
replay without PYTHONPATH, adversarial verifier max_severity=0 and strict row
lint. Missing, duplicate or failed checks fail readiness. Run the complete
Python suite once afterward with a process safety timeout; record all reported
failures and timeouts in health_run with affects_gate=false. Health and elapsed
time do not change readiness. Keep V834 references and conductor unchanged.

## REQ-REPORT-9893-PUBLICATION
Before canonical publication, test exact experiment_id=9893 (integer),
task_id=exp9893-summ-admission and milestone=2026.12.835. Seal checksums,
feature references, no-model-load target provenance, zero generated tokens and
label_access_count=0. Record durable UTC start/end timestamps and disjoint
monotonic phase spans. Flush progress at each boundary and during long work.
Stop measurement by 3300s; bound verification and health before publication.
Replay reauthenticates original evidence and reconstructs views and claims;
rehashed aggregate or feature changes must fail.

## Scenarios
- SCENARIO-REPORT-9893-AUTH: hashes, identities, roles, config and vault refusal.
- SCENARIO-REPORT-9893-RAW: independent probabilities and corrupted diagnostics.
- SCENARIO-REPORT-9893-VIEWS: exact coverage and causal stream isolation.
- SCENARIO-REPORT-9893-GATES: missing checks fail and health has no gate vote.
- SCENARIO-REPORT-9893-PUBLICATION: CLI, cold replay and rehashed tamper rejection.
