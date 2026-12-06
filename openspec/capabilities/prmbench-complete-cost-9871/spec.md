# PRMBench complete-service cost (Exp9871, V833)

## REQ-REPORT-9871-AUTH
Authenticate Exp9861, Exp9774, Exp9868 and Exp9869 seals and native bytes.
Use the first 100 public sealed TEST200 items in order. Never open, hash or
infer TEST200 outcomes. TRAIN300/CAL100 labels may use the sealed public rule.

## REQ-REPORT-9871-LIVE
Run three fresh sequential exclusive GpuLease GPU1 processes with retained
flash_attn=True, L_pad=512, Q4_K_M model digest 7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169.
Use two teacher-forced forwards per item, 600 forwards total, zero generation.
Require zero cross-process probability drift, 100% native Exp9868 parity within
1e-6, and exact typed/selective decisions for both lanes. Retain GPU memory,
utilization, power, temperature, UUID, PID, lease receipts and after-unload
samples; concurrent_model_count=1, runner_selection=single_gpu_leased_gpu1.

## REQ-REPORT-9871-PHASES
Record disjoint start/end/duration monotonic spans for launch, model_load,
compute, validation and publication. Separate process spans from parent spans.
Progress flushes at every boundary, subprocess heartbeat and every ten items.

## REQ-REPORT-9871-ADAPT
Measure actual five-arm Exp9869 durable adaptation on released TRAIN300/CAL100
and a shared read-only guard bundle including CA-OCRC, BayesianPRM, OCS,
e-Closure and OOF-Quantile FST-CP. Disclose shared costs and heuristic scope.
Compute Amdahl ceilings from disjoint warm service components, separately
reporting adaptation scope, without timing thresholds as scientific gates.

## REQ-REPORT-9871-MAP
Map KAEM, ferrotherm, FPGA KAN 2602.02056, KANELÉ, FPGA-ASIC Ising,
Anechoic, CN101, EnerGNN, Extropic Z1/THRML/Thermalizers and Logical
Intelligence Kona/Aleph to operations and integration gaps with primary URLs.
No local FPGA/ASIC/TSU speedup claims; unverifiable capabilities stay explicit.

## REQ-REPORT-9871-GATES
Readiness uses current owned checks and all AST-discovered consumers only.
Require executed CPU tests, 100% owned statements with zero exclusions, ruff,
format check, strict mypy, spec coverage, outside-checkout cold replay,
adversarial max_severity=0 and strict row lint before canonical publication.
Bound historical/E2E/full-suite health after gates, affects_gate=false, and
record all failures/timeouts. Never emit blocked verdicts after live forwards.
Stop measurement by 3300s, reserve verification through 4500s and publish by
4800s. Canonical artifact uses current_milestone_only_v1 and byte-bound evidence.

## Scenarios
- SCENARIO-REPORT-9871-AUTH: sealed inputs, no vault access, drift rejection.
- SCENARIO-REPORT-9871-LIVE: native lanes, leased fresh workers, full telemetry.
- SCENARIO-REPORT-9871-PHASES: spans are disjoint and belong to actual processes.
- SCENARIO-REPORT-9871-ADAPT: durable updates, readback and noninterference.
- SCENARIO-REPORT-9871-MAP: operation map excludes local acceleration claims.
- SCENARIO-REPORT-9871-GATES: full owned coverage and rehashed tamper rejection;
  missing checks disqualify, historical failures never affect readiness.
