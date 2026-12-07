# V836 README Shard B logits (Exp9904)

## REQ-REPORT-9904-AUTH
Authenticate Exp9900, Exp9901, Exp9774 and V835 retro pins. Follow only
Exp9901 public_roster.json, never evaluator_labels.json or source annotations.
Use unique sealed items 300:600 with matching literal answer token boundaries.

## REQ-REPORT-9904-COLLECT
Acquire an exclusive GPU1 GpuLease. Load the pinned Qwen3.8-27B Q4_K_M
weights once with the qualified flash attention, FP32 cuBLAS, graphs disabled,
n_batch=n_ubatch=512 configuration. Clear native memory between exactly 600
teacher-forced conditional/unconditional padded forwards. Generate zero tokens.
Archive float32 pairs at global indices 300,310,...,590. Compare each archive to its
in-memory source exactly; this is a persistence spot check, not a new runtime
canary. Exp9774 supplies the retained deterministic runtime qualification.

## REQ-REPORT-9904-FEATURES
Store standard localized contrastive energy, probability/length and raw-energy
summary vectors for every item. Store answer_token_ids and half-open UTF-8
byte offsets in answer_byte_offsets, plus delta_E_tok_ctx_t, delta_M_ctx_t,
nll_cond_t and entropy_cond_t. Offsets cover exactly the original answer bytes,
including multibyte characters split across tokens. Conditional-minus-
unconditional defines each delta. Exp9909 needs no additional GPU forwards.

## REQ-REPORT-9904-GATES
Gate only owned module/CLI and all AST-discovered test importers. Require
100.0 percent statement coverage, zero exclusions, ruff, format, strict mypy,
spec coverage, outside-checkout cold replay, adversarial max_severity=0 and
strict verdict row lint. Empty, missing or unrun checks fail readiness.
Run tests/python -q once after gating with a process safety timeout. Record
all failures and timeouts as health_run, affects_gate=false. Timing is reported,
never used as an efficacy or readiness threshold.

## REQ-REPORT-9904-PROVENANCE
Persist task-local UTC timestamps and disjoint monotonic model_setup,
tokenization_prep, forward_pass, output_persistence, validation and orchestration
spans. Telemetry includes status, task_id, experiment_id, device, current process,
concurrent_model_count=1 and runner_selection=single_gpu_leased_gpu1.
Emit flushed progress at boundaries, every 15 items, and with a 45s heartbeat.
Stop measurement by 3300s; reserve verification/publication time within 4800s.

## REQ-REPORT-9904-PUBLISH
Unit tests assert milestone=2026.12.836, task_id=exp9904-readme-logits-b and
integer experiment_id=9904 before canonical publication. Hash sidecars, raw
pairs, source references and code. Cold replay recomputes raw features/traces
and the verdict, rejecting altered identity, bytes or reductions. Every scored
artifact declares gate_policy=current_milestone_only_v1. Publish the canonical
JSON only after candidate validation and bounded health receipts are durable.

## Scenarios
- SCENARIO-REPORT-9904-AUTH: reject hash, field, token and hidden-label drift.
- SCENARIO-REPORT-9904-FEATURES: independent numeric and UTF-8 alignment checks.
- SCENARIO-REPORT-9904-COLLECT: 600 forwards, cleanup on errors, 30 exact archives.
- SCENARIO-REPORT-9904-GATES: missing checks fail; historical failures do not gate.
- SCENARIO-REPORT-9904-PUBLISH: cold replay accepts valid evidence, rejects tampering.

Status: specification and tests precede implementation; execution receipts carry verification.

Shard B keeps TRAIN360 roles for orders 300:360 and CAL240 for 360:600.
Raw manifests and traces preserve the global sealed selection_order.
