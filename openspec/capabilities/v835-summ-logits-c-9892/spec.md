# V835 summarization Shard C logit collection

## REQ-REPORT-9892-AUTH
Authenticate pinned Exp9887 retained-runtime score, Exp9774 runtime, Exp9888
public roster and V834 operational retro. Verify SHA256 before reading public
JSON or model/native bytes. Never open or hash evaluator label files, including
symlink targets. Require 900 unique ordered public items and collect only
600:900, with TEST300 roles and identical summary token suffixes.

## REQ-REPORT-9892-COLLECT
Acquire an exclusive GPU1 GpuLease. Retain Exp9774's flash attention, FP32
cuBLAS, disabled graphs, 512 batching and memory_clear before every forward.
Load the pinned Qwen3.8-27B GGUF once. Perform 600 teacher-forced collection
forwards for 300 document/summary and summary-only pairs, generating no tokens.
Archive every tenth pair (600,610,...,890) as raw float32 NPY with SHA256.
Compare all 30 archived pairs against their in-memory float32 arrays and
require bit-exact equality and maximum absolute logit error 0.0. Perform
exactly 600 live forwards, with no additional validation forwards. Release the model and lease
on success and failure; retain completed work and invocation receipts.

## REQ-REPORT-9892-FEATURES
Reduce answer-only full-vocabulary logits in float64 using frozen localized
contrastive energy and probability/length definitions. Persist full raw token
potentials, final ceil(T/4) tail statistics with adjacent spans inside the tail,
and diagnostic CONCOR grounding margin mean(logp(summary|document)-logp(summary)).
No labels, fitted heads, calibration or efficacy claim belong to this task.

## REQ-REPORT-9892-PROVENANCE
Record durable UTC and monotonic task start/end values. Use disjoint monotonic
spans for model_setup, forward_pass, output_persistence, validation and
orchestration. Persist task-scoped GPU1 telemetry with observed/unavailable
status, memory/utilization values or unavailable reason, runner_selection
single_gpu_leased_gpu1 and concurrent_model_count=1. Flush phase boundaries,
native calls and <=20-item progress; run an independent <=60s heartbeat.

## REQ-REPORT-9892-GATES
Use gate_policy current_milestone_only_v1. Readiness requires all owned tests
and tests importing owned modules, 100.0% owned statement coverage with zero
exclusions, ruff check/format, strict mypy, spec coverage and AST importer
inspection. Verify outside-checkout cold replay, adversarial_verify --json
through verifier_check with max_severity=0 and strict verdict row lint before
canonical publication. Missing checks fail closed. Run the repository pytest
suite once after gates with a process safety timeout. Record health_run ran,
passed, failed, timeouts and wall_time_s, affects_gate=false. Wall-clock values
are measurements and never readiness thresholds.

## REQ-REPORT-9892-PUBLISH
Publish results/experiment_9892_v835_summ_logits_c.json with milestone
2026.12.835, task_id exp9892-summ-logits-c and integer experiment_id 9892.
Include the specified schema, checksum, authenticated sidecars, rows and
per_unit_rows. Positive integrity uses summ_logits_c_ready_score=1 and
complete_positive_v835_summ_logits_c; failed checks yield score 0 and
complete_disqualified_v835_summ_logits_c. Cold replay rejects rehashed identity,
row, source, raw vector and feature drift. Health never changes the verdict.

## Scenarios
- SCENARIO-REPORT-9892-AUTH: reject invalid pins, roles and token boundaries.
- SCENARIO-REPORT-9892-COLLECT: archive and replay 30 pairs; clean up failures.
- SCENARIO-REPORT-9892-FEATURES: independently recompute token formulas and tails.
- SCENARIO-REPORT-9892-GATES: missing coverage/checks fail; health is separate.
- SCENARIO-REPORT-9892-PUBLISH: assert exact identity before publication and reject tampering.

Measurement stops by 3300 seconds. Reserve 1200 seconds for verification and
300 seconds for publication within the 4800-second process cap. Leave prior
modules, the conductor and ops/traceability reconciliation files unchanged.
