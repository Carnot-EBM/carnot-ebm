# V834 unconditional capstone (Exp9886)

## REQ-REPORT-9886-AUTHORITY
Authenticate pinned V789–V833 lineage without modifying or importing historical
producers. The V833 capstone hash MUST be
`sha256:6ce93e9098358f21fe319ba81903f128802ce8c923d8b86e2219d61735ca870b`.
Its preserved design and queue hashes MUST be
`sha256:e939f4d070813b119ba006596ff70af41cf433b1c4f1e63f74809187c34b72a4`
and `sha256:46e8a04b67b5e67e32853d7549fd4299cc01ccb92fec1cb4a466efe441403ab8`.
Resolve roadmap rollover only by matching original bytes, including preserved
aliases. Authenticate inputs, code, sidecars, logs and coverage during replay.

## REQ-REPORT-9886-OUTCOMES
Reconcile exactly thirteen unique rows Exp9874–Exp9886 once. Check explicit
milestone `2026.12.834`, exact task_id and exact integer experiment_id on each
row. Missing identity fields and stale or differently typed identities MUST
produce disposition `disqualified`, with observed fields and issues retained.
Preserve producer verdicts, missing inputs, blocks and honest nulls. External
outcomes MUST NEVER make this reconciliation partial or change owned gates.
The capstone identity MUST be `exp9886-capstone`, integer 9886, `2026.12.834`.

## REQ-REPORT-9886-GATES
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

## REQ-REPORT-9886-PROFILE
Record adjacent disjoint monotonic launch, input_load, validation, compute and
publication spans. Profile content hash cached manifests with defensive copies
and hash validation on every lookup. Report timing without timing pass criteria.
No inference model is loaded; random_seed is 9886 and MODEL_SPECS is empty.

## REQ-REPORT-9886-CONTINUATION
Freeze V835 decisions from GSMPlus cohort/shards, science audit, shifted learning,
complete cost, Rust parity and fixture Victris v35. Never retry an honest null
as a win; retain GAP-ORACLE-DISTINCT and the external Victris 1000 ms boundary.
Offload bulky tables to hashed sidecars; primary JSON MUST be strictly below
10,000,000 bytes. Publish only after exact identity assertions and owned gates.

## Scenarios
- SCENARIO-REPORT-9886-DRIFT: changed bytes and rehashed claims fail replay.
- SCENARIO-REPORT-9886-RELOCATION: exact preserved bytes survive rollover.
- SCENARIO-REPORT-9886-HONESTY: upstream nulls and blocks stay diagnostic.
- SCENARIO-REPORT-9886-IDENTITY: omitted, stale and noninteger identities disqualify.
- SCENARIO-REPORT-9886-REPLAY: cold replay checks inputs and validation receipts.
- SCENARIO-REPORT-9886-PROFILE: cold/warm cache validates identical content.
