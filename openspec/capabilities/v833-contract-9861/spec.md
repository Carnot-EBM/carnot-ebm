# V833 contract qualification (Exp9861)

REQ-REPORT-9861-AUTHORITY: Authenticate the activated V833 design and queue by
SHA256 and exact embedded YAML bytes. Require all thirteen ordered tasks
Exp9861–Exp9873, valid prompt formatting, upstream declared gate fields,
and prior failure records with exactly four typed, nonempty fields.
No pre-existing Python module may change or import V833 code. Inspect imports
with AST without importing historical modules.

REQ-REPORT-9861-RETENTION: Preserve V780–V832 lineage in the V833 input manifest.
Authenticate historical_contract_inputs.py without execution or modification.
Authenticate and copy the five passed upstream runtime/head assets, their
sidecars, method authorities, and Exp9860 with preserved V832 design and queue.
Keep Exp9843 and Exp9849 diagnostic-only. Do not open evaluator labels.

REQ-REPORT-9861-GATES: Apply current_milestone_only_v1 to every readiness score.
Require owned tests, all direct importing tests, 100.0% owned statement coverage
with zero exclusions, ruff check, ruff format --check, strict mypy, spec coverage,
AST importer inspection, outside-checkout cold replay, zero-severity adversarial
verification, and strict verdict row consistency before canonical publication.
Missing, empty, duplicate, failed, or unrun checks fail qualification.
Run bounded repository health after gates and record all failures and timeouts.
Health and elapsed measurements never change scores.

REQ-REPORT-9861-MEASUREMENTS: Record five disjoint phases from ordered monotonic
boundaries: launch, input_load, validation, compute, publication. Report phase
duration reconciliation. Profile uncached and content-hash-validated
cached manifest parsing with defensive copies. Measure both routes on the same
bytes. Never use profile timings or phase lengths as readiness thresholds.

SCENARIO-REPORT-9861-AUTHORITY: Byte, task, gate, brace, failure-record, historical
pin, and shared-module mutations fail closed. Archived matching bytes support rollover.
SCENARIO-REPORT-9861-RETENTION: Changed readiness, sidecar bindings, GPU geometry,
or diagnostic continuation boundaries cannot yield positive retained authority.
SCENARIO-REPORT-9861-GATES: Real CLI cold replay recomputes the artifact and rejects
rehashed tampering; owned coverage comes from SQLite execution data. Historical
health failures and timeouts remain non-gating. E2E-018/021 are health checks.
SCENARIO-REPORT-9861-MEASUREMENTS: Cache returns independent copies, reauthenticates
changed content, and cannot mask an invalid digest. Ordered boundaries produce
disjoint phases and reject malformed input without asserting wall-clock speed.
