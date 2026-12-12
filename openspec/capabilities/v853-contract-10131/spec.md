# V853 contract qualification

This contract qualifies Exp10131 through Exp10142. It makes no new science claim.

## REQ-V853-CONTRACT-1

Bind all 12 tasks to exact YAML bytes in the roadmap. Check task order, prompts, and gate declarations.

### SCENARIO-V853-CONTRACT-1

Accept the pinned contract. Reject changed bytes, task fields, invalid prompts, and invalid gate links.

Keep the design's embedded YAML byte-identical to the active corrected queue,
and bind both SHA256 pins and the full task digest to those bytes. Escape only
raw configured prompt literals before formatting; already escaped literals
remain valid. Reject malformed nesting and unknown formatting fields even if
the task digest and embedded YAML match the candidate.

## REQ-V853-CONTRACT-2

Pin V780 through V852 in the V853 manifest. Keep shared files unchanged.
Retain 28 passed scientific assets and 19 sealed audits. Keep V852 Victris and capstone lineage.
Keep Exp10123 diagnostic-only. Keep Exp10125 through Exp10129 blocked-only. Never open evaluator labels.

### SCENARIO-V853-CONTRACT-2

Authenticate each producer and sidecar. Reject changed pins or claims. Check all retained identities and histories.

## REQ-V853-CONTRACT-3

Use current_milestone_only_v1. Run owned tests and all direct consumers found through AST imports.
Require lint, strict types, spec links, cold replay, strict rows, and 100.0 percent owned statement coverage.
Accept clean and info-only verifier reports. Reject warnings, critical flags, crashes, and missing reports.

### SCENARIO-V853-CONTRACT-3

Pass info-only severity zero with one flag and exit one. Fail missing checks and incomplete coverage.

## REQ-V853-CONTRACT-4

Start structured phase timings at runner entry. Report clocks, seed 10131, and SHA256 checksums.
Print flushed timestamps at phase boundaries. Print subprocess heartbeats within 60 seconds.
Treat elapsed time as a measurement. Stop work before the process safety deadline.

### SCENARIO-V853-CONTRACT-4

Check measured phase fields and exact identity. Do not assert elapsed durations.

## REQ-V853-CONTRACT-5

Publish results/experiment_10131_v853_contract.json. Keep primary JSON below 10000000 bytes.
Keep full tasks and rows. Use hashed sidecars for large tables. Import helpers from their defining modules.
Set verifier_is_oracle to false. Set MODEL_SPECS to an empty list.

### SCENARIO-V853-CONTRACT-5

Run strict row lint on the final schema. Cold replay accepts valid results and rejects changed reductions.

## REQ-V853-CONTRACT-6

Run historical health after owned gates. Limit health to 300 seconds.
Record commands, failures, and timeouts. Health results never change gates, scores, or verdicts.

### SCENARIO-V853-CONTRACT-6

Run the full Python suite and bounded E2E checks once. Record their actual status without changing readiness.

## Implementation and validation — 2026-12-12

Implemented in `v853_contract_evidence.py`, `v853_contract.py`, and the Exp10131
CLI. The unchanged 39-test contract suite and seven prompt regression cases pass.
All ten owned gates pass; genuine statement coverage is 279/279 with zero
exclusions. The published primary is 588045 bytes, has `contract_ready_score=1`,
and passes outside-checkout cold replay, adversarial verification and strict rows.
The separate E2E-018/021 and fix-erasure run passes all 35 tests.
The 120-second historical health run records both bundle and full-suite timeouts;
whole-repository tests and coverage remain unverified. Scoped spec tracing passes;
the global audit retains 1141 existing missing references. Reconciliation also
reports the existing architecture date of 2026-10-11. Runner receipts are in
`results/raw/experiment_10131_v853_contract/invocations/1797070056156844813/`.
