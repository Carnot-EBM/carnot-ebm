# V835 unconditional capstone (Exp9899)

## REQ-REPORT-9899-AUTHORITY
Authenticate pinned V789–V834 lineage without modifying or importing historical
producers. The V834 capstone hash MUST be
`sha256:39ab6f62029b3954652d3fc5c9519579bb050e9f8cc893ace0a7f44faf1b9e8c`.
Its preserved design and queue hashes MUST be
`sha256:48498316bdf6afbcdc069ae5861adbe278e32dddecc4ac3bc5a47b567efbfc46`
and `sha256:6dd1420b3afd11667ceaedb710c4b1108968d9eb3ed6578fc4c34b9743816ace`.
Resolve roadmap rollover only by matching original bytes, including preserved
aliases. Authenticate inputs, code, sidecars, logs and coverage during replay.

## REQ-REPORT-9899-OUTCOMES
Reconcile exactly thirteen unique rows Exp9887–Exp9899 once. Check explicit
milestone `2026.12.835`, exact task_id and exact integer experiment_id on each
row. Missing identity fields and stale or differently typed identities MUST
produce disposition `disqualified`, with observed fields and issues retained.
Preserve producer verdicts, missing inputs, blocks and honest nulls. External
outcomes MUST NEVER make this reconciliation partial or change owned gates.
The capstone identity MUST be `exp9899-capstone`, integer 9899, `2026.12.835`.

## REQ-REPORT-9899-GATES
Use `current_milestone_only_v1` in readiness artifacts. Readiness requires
executed owned tests and all existing AST test importers, 100.0% statement
coverage with zero exclusions, ruff, format, mypy strict, spec coverage, outside
checkout cold replay, adversarial verification max_severity zero and strict
verdict row lint. No absent, failed or timed out owned check may pass.
Recompute stable G1–G4 using publication_gate.py --json and retain paper_ready
and unmet_gates. Never use the deprecated blocker count as an operand.
Run bounded historical E2E and `.venv/bin/pytest tests/python -q` after gating;
record commands, receipts, failures, timeouts and wall_time_s in health_run,
with affects_gate=false. Health never changes any score or verdict.

## REQ-REPORT-9899-PROFILE
Record adjacent disjoint monotonic launch, input_load, validation, compute and
publication spans. Profile content hash cached manifests with defensive copies
and hash validation on every lookup. Report timing without timing pass criteria.
No inference model is loaded; random_seed is 9899 and MODEL_SPECS is empty.

## REQ-REPORT-9899-CONTINUATION
Freeze V836 decisions from SUMM cohort/shards, science audit, shifted learning,
complete cost, Rust parity and fixture Victris v36. Never retry an honest null
as a win; retain GAP-ORACLE-DISTINCT and the external Victris 1000 ms boundary.
Offload bulky tables to hashed sidecars; primary JSON MUST be strictly below
10,000,000 bytes. Publish only after exact identity assertions and owned gates.

## Scenarios
- SCENARIO-REPORT-9899-DRIFT: changed bytes and rehashed claims fail replay.
- SCENARIO-REPORT-9899-RELOCATION: exact preserved bytes survive rollover.
- SCENARIO-REPORT-9899-HONESTY: upstream nulls and blocks stay diagnostic.
- SCENARIO-REPORT-9899-IDENTITY: omitted, stale and noninteger identities disqualify.
- SCENARIO-REPORT-9899-REPLAY: cold replay checks inputs and validation receipts.
- SCENARIO-REPORT-9899-PROFILE: cold/warm cache validates identical content.

Missing external reconciliation inputs yield blocked and readiness zero; authenticated
null or blocked producers yield positive when owned reconciliation checks pass.
Record durable task-local UTC start/end timestamps and monotonic endpoints.
All identity expectations come from the frozen thirteen task IDs, without aliases.
