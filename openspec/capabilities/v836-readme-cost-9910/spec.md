# V836 README complete native service cost

Status: implemented and verified by the task-local receipts in Exp9910.

## REQ-COST-9910-1: Native sealed service

Measure the first 100 public, sealed lettucedetect-readme TEST300 requests in
three fresh sequential GPU1 processes. Each process acquires an exclusive
GpuLease and loads the pinned Qwen3.8-27B GGUF once. Retain native flash attention,
FP32 compute, cleared recurrent memory, and L_pad=512. Execute exactly two
teacher-forced forwards per item, 600 total, with zero generated tokens. Require
exact cross-process probabilities and native item decisions on all 100 items.
Do not open TEST300 labels or spans. Bind GPU telemetry to the task and process.

## REQ-COST-9910-2: Controlled preparation reuse

Compare uncached prompt tokenization/padding with reusable padded int32 token
tensors keyed by public content, runtime configuration, model digest and pad ID.
Authenticate cache payloads and require exact tensor equality. Alternate actual
inference preparation arms across processes (uncached, reused, uncached). Measure
both preparation paths within each process, alternating their evaluation order.
Report cache construction separately. Require zero output difference between
arms; do not add forwards beyond the 600-forward budget. Timings and projected
speedups are descriptive measurements and never acceptance thresholds.

## REQ-COST-9910-3: Complete cost accounting

Record durable UTC endpoints and disjoint absolute monotonic spans for setup,
model load, preparation, inference, statistics, item heads, token/span
localization, validation, artifact writes, and orchestration. Measure actual
released TRAIN360 adaptation and causal guard computations from authenticated
released checkpoint feedback. Report cold load, persistent service amortization,
and frozen-LLM Amdahl ceilings with explicit projection assumptions.

## REQ-COST-9910-4: Owned gates and evidence

Gate only executed owned checks and owned consumers under
current_milestone_only_v1. Require 100 percent statement coverage with zero
exclusions, pytest, ruff, formatting, strict mypy, spec traceability, AST consumer
discovery, outside-checkout cold replay, adversarial verification at severity
zero and strict verdict-row lint before canonical publication. Hash-bind raw
measurements, source references and owned code. Independently recompute reductions
and fail closed on missing, changed or incomplete evidence. A bounded repository
health run follows gates and records failures and timeouts with affects_gate=false.

## REQ-COST-9910-5: Identity and external scope

Publish experiment_id integer 9910, task_id exp9910-readme-complete-cost and
milestone 2026.12.836. Include every requested external hardware/Rust lead,
source URL, operation mapping and integration limitation. Every external entry
has local_speedup_claim=false. Preserve citation mismatches and inaccessible
sources explicitly. Never infer local acceleration from an external source.

## SCENARIO-COST-9910-1: Faults cannot qualify

Missing checks, insufficient coverage, drifted inputs or cache content, overlapping
phases, label exposure, incomplete workers, decision mismatch or nonzero output
drift disqualify. A repository health failure or slow measured preparation does
not change an owned readiness score.
