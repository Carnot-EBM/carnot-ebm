# V845 TruthfulQA complete service and causal padding audit

## REQ-REPORT-10029-IDENTITY
All readiness artifacts identify experiment 10029, task
`exp10029-truthfulqa-complete-cost-and-pad-shift`, milestone `2026.12.845`,
integer seed 10029, policy `current_milestone_only_v1`, and a SHA256 checksum.
Frozen Qwen3.8-27B Q4_K_M and native libraries are authenticated. No generation,
evaluator access or new annotation decoding is permitted. Released TRAIN300
outcomes may be replayed from authenticated Exp10027 checkpoints.

## REQ-REPORT-10029-SERVICE
The first 100 public TEST300 requests in frozen roster order run in three fresh,
sequential, leased GPU1 processes at retained Exp9774 padding 512. Each process
performs two memory-cleared teacher-forced forwards per request. Full answer
vocabulary logits and frozen Exp10026 probabilities must have zero cross-process
drift; native FST-CP and Betting e-CRC decisions must match the sealed predictions.
Alternate uncached/reused/uncached preparation; compare both preparation paths
on every request with exactly equal int32 operands. Report cold loads, complete
service components, preparation construction, and frozen-LLM Amdahl ceilings.

## REQ-REPORT-10029-SHIFT
A fourth fresh process scores the exact same ordered requests at padding 1024,
using retained Exp9981 kernel settings. The original retained context capacities
differ (2048 versus 1024): harmonize context capacity to 2048 in both lanes and
record this explicit control. Only padding and its coupled batch/microbatch shape
may differ. Model, tokenizer, prompts, seed, heads and CAL216 thresholds stay fixed.
Report per-item full-logit maximum absolute differences, signed energy and
probability differences, per-policy/arm/alpha accept, abstain, reject transitions,
flip counts/rates, and accepted coverage shifts. Failed acceptance is abstention;
only invalid/nonfinite operands are rejection, and invalid rows fail qualification.
No labels means no risk, accuracy or coverage-guarantee claim. Sources:
https://arxiv.org/abs/2610.28937 and https://arxiv.org/abs/2608.01460.

## REQ-REPORT-10029-ADAPT
Replay durable KAN-CL updates and SLICE, Betting e-CRC and PACE diagnostic guards
on already released TRAIN300, with a patched reader that refuses every other
role. Verify durable state readback and guard noninterference. Measure these
CPU costs separately; do not claim guard efficacy or paper reproduction.

## REQ-REPORT-10029-CLOCK
Initialize clocks at actual runner entry before heavy imports. Persist disjoint,
append-only monotonic launch, input_load, compute, owned_gates, cold_replay,
artifact_gates, health_run and publication intervals, plus disjoint GPU subphases.
Include UTC endpoints, wall time, runner identity and task clock reference.
Emit flushed boundaries, 25-item progress and a heartbeat at most every 45 seconds.
Stop measurement by 3300 seconds, verification by 4500 and publication by 4800.
Task-linked telemetry identifies physical GPU1, one resident model and
`single_gpu_leased_gpu1`; acquire and release an actual exclusive GPU lease.

## REQ-REPORT-10029-GATES
Only current owned tests and AST-discovered consumers gate readiness. Run owned
pytest, zero-exclusion 100% statement coverage for both new production files,
AST importer discovery, ruff, format, strict mypy with direct imports, spec
coverage, outside-checkout cold replay, adversarial verifier and strict row lint
before canonical publication. Clean (-1, exit 0) and info-only (0, exit 1) verifier
receipts pass; warnings, critical flags, timeouts and malformed receipts fail.
Timings never gate except process safety caps. Run the full Python suite once,
after gates, with a timeout; retain every failure/timeout in health_run with
`affects_gate=false`. External leads carry `local_speedup_claim=false`.

## SCENARIO-REPORT-10029-CLEAN
Authenticated operands produce 800 forwards across four unique PIDs, zero drift,
complete frozen decision parity and label-free matched shift measurements.

## SCENARIO-REPORT-10029-TAMPER
Changed input, logits, probability, decision, cohort order, runtime control,
checksum, journal or aggregates is rejected on qualification or cold replay.
Missing/failed owned checks and sub-100% coverage fail readiness.

## SCENARIO-REPORT-10029-HEALTH
A historical suite failure or timeout is recorded without changing V845 scores.

## SCENARIO-REPORT-10029-VERIFIER
Clean and info-only receipts pass; warning and critical receipts fail closed.
