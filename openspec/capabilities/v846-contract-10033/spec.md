# V846 contract qualification

## Requirements

- REQ-REPORT-10033-AUTHORITY: Authenticate complete roadmap bytes and all fourteen ordered task objects for milestone 2026.12.846, experiments 10033–10046. Check the embedded YAML, human table, declared upstream gate fields, prompt formatting and prior failure schema independently. Preserve V780–V845 inputs in the V846 manifest. Keep all pre-existing Python modules unchanged.
- REQ-REPORT-10033-RETENTION: Authenticate and directly retain both passed runtime assets and all fourteen transfer head authorities, including Exp10026 fitted heads. Retain the fourteen sealed audits, Exp10020 roster, Exp10029 causal shift, Exp10031 synthesis and Exp10032 capstone. Preserve sealed labels without opening them. Fail on changed bytes, identity, readiness or sidecar bindings.
- REQ-REPORT-10033-GATES: Readiness requires all owned tests and AST-discovered importing tests, 100 percent owned statement coverage with zero exclusions, ruff, strict mypy, spec coverage, outside-checkout cold replay, adversarial verification and strict row lint. Clean and info-only verifier reports pass. Warnings, critical flags, missing reports and crashes fail. Historical tests run after gates with a time limit and never affect readiness. Use current_milestone_only_v1 in every readiness artifact.
- REQ-REPORT-10033-MEASUREMENTS: Start the clock at runner entry. Record eight adjacent, disjoint, append-only monotonic phases and UTC timestamps. Timing is measurement only. Authenticate the manifest on every cached read.
- REQ-REPORT-10033-PUBLICATION: Publish only validated, stable candidate bytes under experiment 10033, task exp10033-contract, milestone 2026.12.846, integer seed 10033 and a SHA256 reproducibility checksum. Keep historical siblings unchanged. Include retained evidence, full tasks, rows, coverage, gate receipts and health results.

## Scenarios

- SCENARIO-REPORT-10033-AUTHORITY: Reject byte drift, reordered tasks, changed metadata, forward gates, undeclared fields, malformed gate types, prompt braces and altered prior failures. Resolve the next queue before activation and the active queue after activation. Reject changed shared modules.
- SCENARIO-REPORT-10033-RETENTION: Reject identity, readiness and sidecar substitutions for every retained asset and every sealed audit. Check GPU1 padding geometry and all sixteen direct asset identities. Keep label reads at zero.
- SCENARIO-REPORT-10033-GATES: Reject missing, duplicate or failed current checks and incomplete or excluded coverage. Accept clean and info-only reports; reject warning and critical reports. Cold replay recomputes claims and rejects rehashed tampering. Health failures and timeouts do not alter scores.
- SCENARIO-REPORT-10033-MEASUREMENTS: Reject invalid phase boundaries and reordered or overwritten spans. Cached manifests return independent copies and reject changed content.
- SCENARIO-REPORT-10033-PUBLICATION: Preserve canonical bytes on validator rejection, candidate drift or conflicting identity. Assert exact artifact identity before canonical publication.

## Validation

Run the owned pytest module with Coverage.py and zero exclusions, AST importer inventory, ruff check and format, mypy --strict, spec coverage, outside-checkout replay, adversarial_verify.py --json and verdict_row_consistency_lint.py --strict. Run the applicable E2E-018/021 replay checks in the owned tests. Run the complete Python suite once in a time-limited post-gate health run and retain all failures and timeouts.
