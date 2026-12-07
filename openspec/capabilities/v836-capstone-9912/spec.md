# V836 unconditional capstone (Exp9912)

## REQ-REPORT-9912-AUTHORITY
Authenticate all V789–V835 lineage bytes, the preserved V835 design and queue,
and all observed V836 outcome artifacts. Rollover may relocate files but cannot
change hashes. Read no historical producer as executable authority.

## REQ-REPORT-9912-OUTCOMES
Reconcile exactly Exp9900–Exp9912 under milestone `2026.12.836`. Every row records
exact integer experiment identity, exact task identity, milestone and identity_issues.
The capstone identity is `exp9912-capstone`, integer 9912. Upstream blocked, null,
missing or disqualified outcomes remain visible and never imply a partial capstone.
A clean reconciliation is positive; current validation failure disqualifies it.

## REQ-REPORT-9912-SCIENCE
Recompute G1–G4 with publication_gate.py --json; report publication_gate_snapshot
and unmet_gates. Separate item-level GAP-ORACLE-DISTINCT replication, token/span
localization, and Pure-CAL240 alpha=0.10 FST-CP certification. Preserve exact
reported scores, all nulls, and limitations. Include cohort/shards, shifted learning,
complete cost including prep-reuse A/B, Rust parity, and Victris summaries.
Engineering readiness and calibration certification do not upgrade scientific nulls.

## REQ-REPORT-9912-GATES
Use gate_policy=current_milestone_only_v1 in all readiness artifacts. Only current
owned checks and AST-discovered importing tests affect reconciliation readiness.
Require actual owned pytest, 100.0% statements with no exclusions, ruff lint/format,
strict mypy, spec coverage, outside-checkout cold replay, adversarial max_severity=0,
and strict verdict-row consistency before canonical publication. Run one bounded
post-gate full Python health suite, recording all failures/timeouts with affects_gate=false.
Wall times are measurements, never pass criteria; the external Victris 1000 ms budget
remains an upstream gate. No model load, generation or hardware claim occurs here.

## REQ-REPORT-9912-PROFILE
Use disjoint adjacent monotonic phase spans, durable UTC/monotonic endpoints,
authenticated content-hash caching with cold/warm measurements, and hashed
sidecars. Primary JSON must be strictly smaller than 10,000,000 bytes.
Publish atomically and reject byte, log, coverage or reduction drift on replay.

## REQ-REPORT-9912-CONTINUATION
Freeze honest V837 continuation conditions for every branch. Retain closed nulls;
new scientific claims require fresh preregistered evidence and frozen methods.
Keep preserved artifacts and pre-existing source files read-only.

## Scenarios
- SCENARIO-REPORT-9912-AUTHORITY: edited bytes, identity types and stale pins fail closed.
- SCENARIO-REPORT-9912-GATES: absent, unrun or failed owned checks fail readiness.
- SCENARIO-REPORT-9912-SCIENCE: distinct scientific outcomes never upgrade one another.
- SCENARIO-REPORT-9912-CONTINUATION: health failures leave honest reconciliation intact.
- SCENARIO-REPORT-9912-DRIFT: warm caches still authenticate bytes before decoding.
- SCENARIO-REPORT-9912-IDENTITY: booleans, floats and aliases cannot satisfy identity.
