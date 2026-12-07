# V837 tool-output Shard B logits (Exp9917)

## REQ-REPORT-9917-AUTH
Authenticate SHA256 pins for Exp9774, Exp9913, Exp9914 and the V836 retro.
Follow only the sealed public_roster.json, never evaluator_labels.json or
source annotations. Validate 900 unique items, contexts and SWE instances;
collect sealed TRAIN360/CAL240 Shard B items 300:600 with literal answer boundaries.

## REQ-REPORT-9917-COLLECT
Acquire exclusive GPU1 GpuLease, CUDA_VISIBLE_DEVICES=1. Load pinned frozen
Qwen3.8-27B Q4_K_M once using gpu1_fa_fp32_nographs_nb512, flash_attn=True,
GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, n_gpu_layers=-1, L_pad=512 and memory
clearing between exactly 600 conditional/unconditional teacher-forced forwards.
Generate zero tokens. Archive 30 float32 pairs at 300,310,...,590 with SHA256 pins.
Repeated archive readbacks must have max_abs_logit_error=0.0; retained Exp9774
qualifies determinism, and no additional GPU forwards are permitted.

## REQ-REPORT-9917-FEATURES
From these same passes, retain answer token IDs, half-open UTF-8 start_byte /
end_byte offsets and float64 delta_E_tok_ctx_t, delta_M_ctx_t, delta_D_ctx_t,
nll_cond_t and entropy_cond_t for every answer token. All deltas are conditional
minus unconditional. E_tok_t=-z_t[y_t], M_t=-logsumexp(z_t), and
D_t=-z_t[y_t]+logsumexp(z_(t+1)). Retain T+1 prediction rows including the
post-answer normalizer from the same padded pass, so the final token has a
measured spill rather than fabricated padding. Also retain standard item-level
contrastive-energy and probability/length vectors. Numerical reduction uses
float64; raw logits remain float32. Temporal multi-signal motivation:
https://arxiv.org/abs/2608.18115 ; spill: https://arxiv.org/abs/2602.18671 .
This collector establishes custody and features, not detector efficacy.

## REQ-REPORT-9917-GATES
Gate only owned code and every AST-discovered test importer. Require nonempty
executed checks: owned pytest, 100.0% statement coverage with zero exclusions,
ruff check, ruff format --check, mypy --strict, spec coverage, outside-checkout
cold replay, adversarial_verify --json max_severity=0 through verifier_check,
and strict verdict-row consistency lint. Missing/failed checks fail readiness.
Run .venv/bin/pytest tests/python -q once after gates with a safety timeout;
record ran, passed, failed, timeouts, wall_time_s and affects_gate=false.
Health results never change score/verdict. Timing is measured, never a gate.

## REQ-REPORT-9917-PROVENANCE
Persist task-local UTC start/end timestamps and disjoint monotonic phase spans:
setup, preparation, model_load, inference, statistics, validation, write.
Task-linked durable GPU telemetry includes monitor_available boolean, measured
utilization/VRAM/temperature or explicit unavailable reason, process identity,
concurrent_model_count=1, runner_selection=single_gpu_leased_gpu1.
Flush every phase boundary, before/after model load and subprocesses, every
25 items and a 45s heartbeat. Stop measurement by 3300s, reserving verification
and publication within the 4800s cap.

## REQ-REPORT-9917-PUBLISH
Owned tests assert milestone=2026.12.837, task_id=exp9917-tool-logits-b and exact
integer experiment_id=9917 before canonical publication. Publish pinned feature,
token-trace and raw-pair sidecars, current work receipts, exact forward counts,
label_access_count=0 and gate_policy=current_milestone_only_v1. Cold replay
checks identity, source/code hashes, offsets, all signals, raw features and
readiness, rejecting rehashed tampering. Publish only after candidate checks and
bounded health receipts. Complete positive/disqualified verdicts reflect evidence.

## Scenarios
- SCENARIO-REPORT-9917-AUTH: reject altered sources, tokens and hidden labels.
- SCENARIO-REPORT-9917-COLLECT: 600 forwards, exact archives, cleanup on failure.
- SCENARIO-REPORT-9917-FEATURES: independent five-signal math and UTF-8 splits.
- SCENARIO-REPORT-9917-GATES: absent checks fail; health never affects gate.
- SCENARIO-REPORT-9917-PUBLISH: valid replay and rehashed tamper rejection.

Status: spec and tests written before implementation; receipts record validation.
