# V852 unconditional capstone

## REQ-V852-CAPSTONE-1

Authenticate all 13 upstream slots and the capstone identity receipt.
Require exact integer experiment IDs, exact task IDs, and milestone `2026.12.852`.
Require integer seeds, SHA256 checksums, and `current_milestone_only_v1`.
Keep missing identities unknown. Keep diagnostics separate from producer outcomes.

### SCENARIO-V852-CAPSTONE-1

Valid receipts retain all 14 rows. Wrong identities and changed bytes fail authentication.
Missing outcomes stay visible. External failures produce `blocked`, never `partial`.

## REQ-V852-CAPSTONE-2

Preserve V789 through V851 references without edits or historical execution.
Freeze 63 history entries in the input manifest. Pin the prior capstone and manifest.
Keep `historical_contract_inputs.py` and all pre-existing shared modules unchanged.

### SCENARIO-V852-CAPSTONE-2

The manifest retains every V851 history entry and adds V851 anchors.
Changed history bytes and manifest pins fail authentication.

## REQ-V852-CAPSTONE-3

Run `scripts/publication_gate.py --json`. Derive G1 through G4 from its stable result.
Set `paper_ready` to their conjunction. List every unmet gate.
Retain Exp10119, Exp10120, Exp10121, Exp10128, and Exp10129 summary sources.
Keep rejected claims separate from admitted measurements. Infer no scientific win from qualification.
Freeze V853 work for cais/mmlu 30-head pure-Rust parity and native C2 complete-service cost.
Require the next unexposed verification authority. Keep pretraining exposure unknown.

### SCENARIO-V852-CAPSTONE-3

G2 failure keeps publication unready. Rejected science has no admitted measurements.
Continuation records retain nulls, missing cells, dependent cohorts, and claim limits.

## REQ-V852-CAPSTONE-4

Gate only owned code and existing tests that import it, found through AST inspection.
Require passing tests, Ruff, strict mypy, spec references, and 100.0 percent owned statement coverage.
Use direct imports from defining modules. Fail closed when required checks did not run.
Use one verifier check for clean, information, warning, and critical reports.
Admit clean and information reports only. Require strict row lint success.

### SCENARIO-V852-CAPSTONE-4

Missing checks, warnings, critical findings, and missing statements fail local readiness.
Upstream results and health results never change local readiness.

## REQ-V852-CAPSTONE-5

Keep primary JSON strictly below 10 MB. Move bulky evidence into SHA256-hashed sidecars.
Cold replay must authenticate sources and rebuild claims. Reject rehashed invented claims.
Emit rows, per-unit rows, gate receipts, health receipts, and checksum provenance.

### SCENARIO-V852-CAPSTONE-5

The real CLI replays outside the checkout. Changed sidecars and invented summaries fail replay.
The final schema passes strict row lint and remains below the size limit.

## REQ-V852-CAPSTONE-6

Load no model. Emit empty MODEL_SPECS, zero tokens, and `verifier_is_oracle=false`.
Initialize phase timings at runner entry. Record clocks, timestamps, and runner identity.
Flush timestamped progress at phase boundaries and around subprocess calls.
Emit heartbeats at most 60 seconds apart. Keep timing descriptive.
Stop measurement by 3300 seconds. Keep execution within 4800 seconds.
Run bounded health checks after owned gates. Limit their total budget to 300 seconds.
Record commands, all observed failures, timeouts, and raw logs. Health never affects gates.

### SCENARIO-V852-CAPSTONE-6

The runner publishes every slot after gates and bounded health checks.
Process timeouts retain logs. Tests impose no wall-clock performance assertions.
