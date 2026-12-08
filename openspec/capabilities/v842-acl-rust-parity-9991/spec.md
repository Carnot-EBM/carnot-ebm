# V842 ACL safe native scorer

FR-05 / FR-08 / NFR-01 / NFR-02. Numerical deployment parity is not efficacy.

## REQ-ACLRUST-9991-PARITY
Independently replay all 840 admitted lettucedetect-acl items, 22 item heads
(including CGM, TOUCKAN 2610.29909, KAN-TSL, SVGP-KAN and 12 transfers),
three token heads and byte-aligned eight-token spans. Rust forbids unsafe code.
Require finite probability and token discrepancies <=1e-12 and exact agreement
on every decision. Batch speedup is descriptive and never gates.

## REQ-ACLRUST-9991-CUSTODY
Authenticate admission, frozen parameters, public traces and both prediction
seals. Never open annotation stores or TEST300 labels/spans. Use only numerical
CAL240 rank operands reconstructed from sealed TRAIN300/CAL240 diagnostics.
Apply FST-CP, SCRC, SAFER, SCoRE, CiteGuard item/token/span BH/BY, HG-CRC,
DS-CP with CAL self exclusion, CSA, CLIFT and e-Closure. Fail closed on drift.

## REQ-ACLRUST-9991-GATES
Use experiment_id=9991, task_id=exp9991-acl-rust-parity,
milestone=2026.12.842 and gate_policy=current_milestone_only_v1.
Require owned pytest plus AST-discovered test consumers, lint, format, strict
mypy with imports from defining modules, spec coverage, native fmt/clippy/tests/
release build, zero unsafe tokens, 100% owned Python statements with zero
exclusions and native line/function coverage, cold replay, adversarial verifier
and row lint. Missing, duplicate, unrun or failed checks fail readiness.
Verifier passes iff loaded, not timed out, max severity <=0, warning/critical
counts zero, every flag info, and exit code 0 or 1.

## REQ-ACLRUST-9991-PROVENANCE
Publish one top-level max_abs_prob_diff_all_heads with nested parity_breakdown,
identity, target_model, MODEL_SPECS=[], no_model_load, verifier_is_oracle=false,
rows, per_unit_rows, coverage and all check receipts. Start monotonic clocks at
runner entry; append disjoint launch, input_load, compute, owned_gates,
cold_replay, artifact_gates, health_run and publication spans. Include explicit
task_timestamps and task_clock_reference. Flush boundaries and heartbeat child
work at least every 60 seconds. Stop measurement by 3300s and finish by 4800s.
Run repository health only after gates with total hard limit <=600s; record all
failures/timeouts and retained full logs. Health never changes score or verdict.

## SCENARIO-ACLRUST-9991-REPLAY
All 18,480 item/head predictions and all token/span predictions agree with the
sealed Python result; altered scores, decisions, identities, hashes or gates
fail cold replay even with a recomputed artifact checksum.

## SCENARIO-ACLRUST-9991-SEVERITY
Clean -1 and info-only 0 pass; warning 1, critical 2, missing, unloaded,
timeout and crash reports fail. Operational docs are reconciled by conductor.
