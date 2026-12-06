# V835 summarization Shard A logit collection (Exp9890)

## REQ-REPORT-9890-AUTH
Authenticate immutable Exp9887 retained runtime score 1, Exp9774 qualified
GPU1 pad512 configuration, Exp9888 authority and SHA256 public roster.
Read only public Document/Summary rows 0:300; evaluator paths, including
symlinks, are forbidden before hashing. Label access count remains zero.

## REQ-REPORT-9890-COLLECT
Acquire the exclusive GPU1 GpuLease, load the pinned Qwen3.8-27B GGUF once,
and perform conditional Document+Summary and unconditional Summary forwards
using the exact sealed token boundaries. Clear model memory before each
pad512 pass. Collect 300 items / 600 forwards, generate zero tokens, archive
30 evenly spaced float32 NPY pairs with SHA256, and repeat four archived
pairs to require bit-exact zero maximum logit error (eight validation forwards).
Keep actual attempted/completed receipts, failures, and safe unload evidence.
Stop measurement within 3300 seconds of task launch.

## REQ-REPORT-9890-FEATURES
Store full token-level localized contrastive energy, probability/length,
tail-span and CONCOR grounding-margin statistics in float64 from full-vocabulary
float32 response logits. Preserve conditional, unconditional, and contextual
M_t, D_t, E_tok_t, nll_t, entropy_t; tail spans use the final ceil(T/4) tokens;
CONCOR gain_t is unconditional nll minus conditional nll, with its mean.
No efficacy, calibration or correctness claim is made without labels.

## REQ-REPORT-9890-PROVENANCE
Record durable task-local UTC start/end and monotonic start/end timestamps,
disjoint monotonic model_setup, forward_pass, output_persistence, validation,
and orchestration spans. Include task/device-index-1 telemetry with observed
or explicit unavailable status/reason, memory/utilization, one concurrent model,
and runner_selection=single_gpu_leased_gpu1. Flush every phase and operation;
a background heartbeat runs every 45 seconds; item progress every 20 items.

## REQ-REPORT-9890-GATES
Readiness depends only on owned code plus AST-discovered importer tests.
Require executed passing owned pytest, 100 percent statement coverage without
exclusions, ruff check/format, strict mypy, spec traceability, outside-checkout
cold replay, adversarial verifier_check max_severity=0 and strict row lint.
Use gate_policy=current_milestone_only_v1. Run the full Python suite once as a
bounded post-gate health run with affects_gate=false and explicit failures and
timeouts. Duration is a measurement, never a scientific acceptance threshold.

## REQ-REPORT-9890-PUBLISH
Before publishing, an owned unit test asserts milestone 2026.12.835, exact
task_id exp9890-summ-logits-a and integer experiment_id 9890. Publish authenticated
feature/raw manifests and all required schema/provenance fields, positive or
honestly disqualified. Cold replay rehashes code/sources/sidecars, recomputes
archived features and reduction, and rejects rehashed identity/aggregate drift.

## Scenarios
- SCENARIO-REPORT-9890-AUTH: mutated authority, runtime, roster or tokenizer fails.
- SCENARIO-REPORT-9890-COLLECT: partial work and deterministic drift disqualify.
- SCENARIO-REPORT-9890-FEATURES: independent synthetic reductions match formulas.
- SCENARIO-REPORT-9890-GATES: missing checks/coverage fail; health stays separate.
- SCENARIO-REPORT-9890-PUBLISH: direct CLI/replay and tamper rejection qualify.
