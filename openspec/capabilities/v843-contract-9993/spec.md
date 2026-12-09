# V843 contract qualification (Exp9993)

## REQ-REPORT-9993-AUTHORITY
Authenticate the complete embedded YAML bytes against the queue, the exact 13 ordered
V843 task IDs (9993 through 10005), full task digest, prompt formatting, prior failure
schemas and structured gates pointing backwards to explicitly declared artifact fields.
Resolve pinned active authority through preserved V843 copies after rollover.

### SCENARIO-REPORT-9993-AUTHORITY
Reject whitespace, prompt, ID, gate shape, declaration, hash and preserved archive tampering.
Keep V780-V842 history data-driven and historical_contract_inputs.py byte-identical.

## REQ-REPORT-9993-RETENTION
Retain by SHA256 both runtime authorities (9981/9774), twelve transfer head authorities
(9987/9958/9933/9920/9907/9894/9881/9868/9838/9825/9812/9799), and qualified V842
lineage (9979-9989,9991-9992). Authenticate producer identities and bound sidecars
without opening evaluator_labels.json. Exp9990 is diagnostic-only, never readiness authority.

### SCENARIO-REPORT-9993-RETENTION
Reject producer identity/readiness and sidecar substitutions; preserve scientific nulls
without upgrading them to scientific success. Historical diagnostics remain diagnostic.

## REQ-REPORT-9993-GATES
Under current_milestone_only_v1, gate only current owned code and all AST-discovered
importing tests, measured 100% statements with zero exclusions, ruff/check format,
strict mypy with direct helper imports, spec coverage, cold replay, adversarial verifier
and strict row lint. Missing or failed checks fail closed. Unified verifier accepts
only loaded, non-timeout clean/info reports with max severity <=0, zero warning/critical
counts, exclusively info flags and exit code 0 or 1. Publish exact integer identity
9993, milestone 2026.12.843, task exp9993-contract, integer random_seed=9993 and
sha256 reproducibility_checksum. No model is loaded; MODEL_SPECS=[], verifier_is_oracle=false.

### SCENARIO-REPORT-9993-GATES
Exercise clean -1/info 0/warning 1/critical 2, malformed reports, crash and timeout.
Reject absent checks, fabricated coverage and rehashed aggregate tampering. Run
E2E-018/021 and repository pytest only after gates with total health budget <=600s;
record commands, all failures and timeouts without changing any score or verdict.

## REQ-REPORT-9993-MEASUREMENTS
Flush runner-entry and check progress; append eight adjacent monotonic phases once:
launch, input_load, compute, owned_gates, cold_replay, artifact_gates, health_run,
publication. Emit UTC start/end, wall duration, clock reference, runner identity,
target_model provenance, phase basis, rows and gate summary. Timings are measurements.

### SCENARIO-REPORT-9993-MEASUREMENTS
Reject reordered, overlapping, nonfinite or rewritten phase spans. Health failures
and measured wall-clock duration cannot affect qualification. Stop after stable publication.
