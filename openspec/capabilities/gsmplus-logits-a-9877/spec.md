# V834 GSM-Plus Shard A logit collection

## REQ-REPORT-9877-AUTH
Authenticate retained Exp9774, Exp9874 contract, Exp9875 authority, V833 retro,
the pinned GGUF/native libraries, and only the sealed public_roster.json projection.
Validate all 900 public identities and aligned token boundaries; select items 0:300.
Never open evaluator labels, including via symlinks; label_access_count stays zero.

## REQ-REPORT-9877-COLLECT
Use exclusive GPU1 GpuLease, exactly one loaded pinned Qwen3.8-27B model,
runner_selection=single_gpu_leased_gpu1, retained pad512 single-pass memory_clear,
flash attention, FP32 cuBLAS and disabled CUDA graphs. Generate zero tokens.
Collect 600 collection forwards plus eight separately counted repeat forwards.
Archive every tenth dual-pass pair (30), authenticated float32 .npy files.
Repeat indices 0, 100, 200, 290 with exactly zero absolute logit error.
Flush progress at boundaries, every 25 items and at least every 45 seconds.

## REQ-REPORT-9877-FEATURES
Compute frozen localized contrastive energy, raw energy and probability/length
features in float64 from logits alone. Preserve token potentials for replay.
PACR diagnostic treats each teacher-forced token position as a confidence step:
confidence=exp(-nll), x=t/(T-1); slope=sum((x-mean(x))*(p-mean(p)))/sum((x-mean(x))^2),
zero for T=1. Record conditional/unconditional slopes and their difference.
No outcome inference, model generation, calibration or efficacy claim.

## REQ-REPORT-9877-GATES
Gate only owned code and its importing tests: pytest, 100.0% statements with zero
exclusions, ruff, format, strict mypy, spec coverage, outside-checkout cold replay,
adversarial max_severity=0, strict verdict row lint. Missing checks fail closed.
Run bounded repository health once after gates, affects_gate=false, retaining
failures, timeouts and wall duration. Timing is descriptive, never a score gate.
Use gate_policy=current_milestone_only_v1 on scored artifacts.

## REQ-REPORT-9877-PUBLISH
Before canonical publication, owned tests assert milestone=2026.12.834,
task_id=exp9877-gsmplus-logits-a and integer experiment_id=9877.
Publish authenticated sidecars, current-work invocation receipts, loaded identity,
GPU availability/utilization/memory/power/temperature samples and monotonic disjoint
model_setup, forward_pass, output_persistence, validation, orchestration spans.
Reduce every count and readiness claim from retained evidence; cold replay rejects
rehashed identity, source, row, feature or verdict tampering. Stop measurement at
3300 seconds, preserving verification/publication time within the 4800-second cap.
