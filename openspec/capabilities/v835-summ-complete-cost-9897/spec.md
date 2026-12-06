# V835 summarization complete service cost (Exp9897)

## REQ-COST-9897 — Authenticated sealed inputs
Authenticate pinned Exp9774 runtime, Exp9894 frozen 15-head exports in both
calibration lanes, and Exp9895 released-feedback checkpoint and request.
Never open evaluator_labels.json; TEST300 label access must remain zero.
Use the first 100 sealed HaluEval/summarization TEST300 requests in order.

## REQ-COST-9897-1 — Native measurement and cost decomposition
Run three fresh sequential exclusive GpuLease GPU1 processes, one loaded model
each, using gpu1_fa_fp32_nographs_nb512. Execute exactly 200 memory-cleared
teacher-forced forwards per process, 600 total, zero generated tokens.
Require zero cross-process probability drift and exact native decision parity
across all 15 heads and both calibration lanes. Retain task-scoped GPU sensor
samples with observed/unavailable status and disjoint absolute monotonic spans.
Separate cold model loading from per-item persistent-model forward/service cost.
Project repeated-shard reuse savings and measured-component Amdahl ceilings;
latency and savings are descriptive measurements, never pass/fail thresholds.

## REQ-COST-9897-2 — Adaptation and external inventory
Time actual durable released-feedback adaptation and the unchanged V835
CFC-PAC, CiteGuard BH-FDR, Paraphrase-UQ, DUET and Screened HardNet++ diagnostic
bundle. Record unsupported measurements explicitly. Separately time primary-first
hierarchical FST-CP and e-Closure certification on released CAL150 only.
Preserve learner noninterference and authenticated checkpoint readback.
Map all requested 2026 Ising, Rust/WebGPU EBM, KAN, Extropic and Logical
Intelligence leads to local operations, recording citation mismatches honestly.
Every external entry has local_speedup_claim=false.

## REQ-COST-9897-3 — Owned qualification and publication
Readiness uses current owned checks and any AST-discovered test importers only.
Require owned pytest, 100% statements with zero exclusions, ruff, format,
mypy --strict, spec coverage, AST importer inventory, outside-checkout replay,
adversarial verifier maximum severity zero and strict verdict-row lint.
Run the full Python suite once with a time limit after gates; health_run records
commands, failures and timeouts, affects_gate=false. Publish only after gates.
Exact artifact identity: integer experiment_id=9897,
task_id=exp9897-summ-complete-cost, milestone=2026.12.835.
Every scored artifact uses gate_policy=current_milestone_only_v1.
Keep durable task-local UTC start/end timestamps, duration and monotonic phases.
Stop measurement by 3300s and publication before the 4800s process safety cap.

## SCENARIO-COST-9897 — Negative controls and replay
Reject changed input hashes, label paths, runtime/order/head drift, missing checks,
missing coverage, probability or decision drift, invalid/overlapping spans,
missing telemetry and altered replay reductions. Health failures do not affect
readiness. Unit tests assert the exact publication identity before live publication.

A publication-only restart may retain the three completed live runtime sidecars.
It preserves the original task start and deadline, reruns current owned gates,
sets resumed_live_measurements=true, and never repeats the measured forwards.
The verdict suffix must exactly identify v835_summ_complete_cost.
