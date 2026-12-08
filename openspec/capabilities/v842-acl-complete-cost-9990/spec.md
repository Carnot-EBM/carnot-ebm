# V842 ACL native complete-service cost

## Requirements

- REQ-COST-9990-1: Authenticate the retained Exp9981, Exp9987 and Exp9988
  bytes. Select the first 100 sealed lettucedetect-acl TEST300 public items.
  Never decode TEST labels or annotation spans. Use the qualified native
  L_pad=1024 FP32 flash-attention configuration and frozen Exp9987 heads.
- REQ-COST-9990-2: Execute three fresh sequential GPU1 processes under GpuLease,
  200 teacher-forced forwards each, no generation. Alternate inference preparation
  arms uncached/reused/uncached and paired preparation measurement order. Require
  exact tensor equality, zero cross-process probability drift, native error at
  most 1e-6 and exact decision parity. Record task-linked GPU telemetry.
- REQ-COST-9990-3: Measure released TRAIN300 durable adaptation and guard overhead
  without TEST feedback. Report cold loads, persistent-load amortization and
  frozen-LLM Amdahl projections. Wall times never decide readiness.
- REQ-COST-9990-4: Start monotonic clocks at runner entry. Append closed,
  nonoverlapping phase receipts with task/PID identity; retain fine subphases,
  task_timestamps and task_clock_reference. Flush phase and loop progress.
- REQ-COST-9990-5: Gate only owned code and AST-discovered test consumers, with
  100 percent owned statement coverage, zero exclusions, strict mypy exit 0,
  lint, formatting, spec coverage, cold replay, adversarial verifier and row lint.
  Import helpers directly from their defining modules. The verifier passes iff
  not timed_out, loaded, max_severity <= 0, no warnings or criticals, all flags
  info, and exit_code in (0, 1). Test severity -1, 0, 1 and 2.
- REQ-COST-9990-6: Emit exact identity (9990, exp9990-acl-complete-cost,
  2026.12.842), current_milestone_only_v1, explicit target-model provenance,
  closed-enum verdicts, all requested cost fields, authenticated raw receipts,
  rows and per-unit rows. Run bounded repository health after gates, at most
  600 seconds, record failures/timeouts, and keep health independent of scores.
- REQ-COST-9990-7: Map KLIMA RCAM/Hopfield SAT (2501.07733), continuous MaxSAT
  neural relaxation (2504.01173), WL-bounded GNN-SAT (2602.08745), Onsager FPGA
  (2610.13368), higher-order Versal PUBO (2610.40522), KANELE, 2512.18921,
  KA-CIM, jaxKAN, kanx, Rust burn-efficient-kan, Extropic Z1/THRML/Torx/
  Thermalizers and Logical Intelligence Kona 1.0/Aleph to operations and gaps.
  Every mapping has zero local speedup claims and an explicit source status.

## Scenarios

- SCENARIO-COST-9990-1: Changed public inputs, cached tensors, artifact rows or
  source hashes fail authentication or replay; missing checks fail readiness.
- SCENARIO-COST-9990-2: Info-only verifier exit 1 passes; warning, critical,
  timeout, unloaded or non-info flags fail. Historical failures cannot change
  an otherwise identical owned gate result.

## Validation

Owned pytest with zero-exclusion statement coverage; ruff and format; strict
mypy with /dev/null config; spec coverage; native three-process run; cold replay
outside checkout; adversarial_verify.py; verdict row consistency lint; one
bounded full Python health run. Publication is local only. Reconciliation docs
are owned by the conductor's separate reconciliation step.
