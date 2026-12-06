# V834 GSM-Plus complete service cost

## REQ-COST-9884: authenticated label-free native service

Authenticate retained Exp9774 (d25229b4...), Exp9881 frozen fitted heads and
TEST predictions, and Exp9882 online request/state by SHA256. Never open the
label vault. Only sealed released TRAIN450 outcomes and CAL150 feedback may
enter adaptation. TEST300 label access count stays zero.

Run the first 100 public sealed TEST300 requests in three fresh sequential
GPU1 processes under exclusive GpuLease. Preserve native pad512 flash attention,
FP32 cublas, disabled graphs and memory-clear dual passes. Require 200 forwards
per process, 600 total, no generated tokens, three distinct PIDs, zero cross
process probability drift, probability parity within 1e-6 and exact native
policy/typed-decision parity across both 14-head lanes.

## REQ-COST-9884-1: auditable phases and compute telemetry

Record disjoint absolute monotonic spans with start/end/duration and owner PID
for model_setup, forward_pass, output_persistence, validation and orchestration.
Attach measured or explicitly unavailable GPU utilization, used/free memory,
power and temperature samples to forward spans. Bind loaded model path/hash,
runner_selection=single_gpu_leased_gpu1 and concurrent_model_count=1.
Timing is descriptive; no latency or speed threshold enters readiness.

## REQ-COST-9884-2: released-feedback adaptation and external map

Measure durable five-arm adaptation, the shared causal CCT2609.10737,
ConformalThinking2602.03814, ORCA2604.01170 and CSPO diagnostics, plus primary
pure CAL150 Minimum-Support OOF-Quantile FST-CP and e-Closure2610.35821.
Report shared costs without attributing them to individual papers. Preserve
native outputs and disclose heuristic scope. Compute measured Amdahl ceilings.
Map P-dit2605.24408, million-pbit2606.25313, kan-rust, ferrotherm, jaxKAN,
Extropic Z1/THRML and Logical Intelligence Kona/Aleph to candidate operations
with integration gaps and local_speedup_claim=false.

## REQ-COST-9884-3: current code gates and durable publication

Require executed owned tests including every importing consumer, 100 percent
statement coverage with zero exclusions for module and CLI, ruff check/format,
strict mypy, spec coverage, outside-checkout cold replay, adversarial JSON
verification with maximum severity zero and strict row lint before publication.
Missing checks fail closed. Readiness artifacts use current_milestone_only_v1.
Run bounded post-gate historical/E2E and repository Python health once; record
commands, failures and timeouts with affects_gate=false. Health cannot change
readiness. Stop measurement at 3300 seconds and publication before 4800 seconds.
The artifact identity is integer experiment_id=9884, exact milestone=2026.12.834
and task_id=exp9884-gsmplus-complete-cost. Publish checksum-bound raw evidence.
