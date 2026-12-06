# V834 GSM-Plus Shard B logit collection

## REQ-REPORT-9878-AUTH
Authenticate retained Exp9774, Exp9874 contract, Exp9875 authority, V833 retro,
the pinned GGUF/native libraries, and only the sealed public_roster.json projection.
Validate all 900 public identities; select exactly items 300:600, shard b,
with 150 TRAIN450 and 150 CAL150 items and 60 items per perturbation type.
Keep global selection_order values 300 through 599 in every output row.
Never open evaluator labels, including through symlinks; label_access_count is zero.

## REQ-REPORT-9878-COLLECT
Use an exclusive GPU1 GpuLease, one pinned Qwen3.8-27B model, and
runner_selection=single_gpu_leased_gpu1. Retain gpu1_fa_fp32_nographs_nb512,
CUDA_VISIBLE_DEVICES=1, flash_attn=True, GGML_CUDA_DISABLE_GRAPHS=1,
GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F=1, n_batch=n_ubatch=L_pad=512,
single-pass memory_clear and zero generated tokens. Collect 600 forwards.
Archive every tenth dual-pass pair (global indices 300,310,...,590) in 30 pairs
of authenticated float32 .npy files. Repeat global indices 300,400,500,590
using eight separately counted validation forwards and require exactly zero error.
Retain attempted/completed invocation receipts and release the model and lease
on success or failure. Flush at every phase and call boundary, every 25 items,
and at least every 45 seconds. Stop measurement by 3300 seconds.

## REQ-REPORT-9878-FEATURES
Compute frozen localized contrastive energy, raw energy, probability/length,
and token potentials in float64 from logits alone. PACR is a frozen diagnostic:
confidence=exp(-nll_t), x=t/(T-1), OLS slope of confidence on x; zero for T=1.
Record conditional and unconditional slopes and their difference. Do not fit
anything, infer outcomes, read labels, generate tokens, or claim efficacy.

## REQ-REPORT-9878-PROVENANCE
Record loaded model path, architecture and pinned SHA256, concurrent_model_count=1,
runner_selection=single_gpu_leased_gpu1 and current process identity.
Record disjoint monotonic spans for model_setup, forward_pass,
output_persistence, validation and orchestration, including repeated spans.
Sample every compute span and record GPU availability, utilization_gpu_pct,
used_mb, free_mb, power_w, temperature_c; unavailable values need an explicit reason.

## REQ-REPORT-9878-GATES
Gate only owned code and importing tests: pytest, 100.0% statement coverage
with zero exclusions, ruff, format, strict mypy, spec coverage, outside-checkout
cold replay, adversarial max_severity=0 and strict verdict row lint.
Missing or unrun checks fail. Put gate_policy=current_milestone_only_v1 in
every scored artifact. Run the requested repository pytest once with a safety
timeout after gates; retain ran, passed, failed, timeouts and wall_time_s,
affects_gate=false. Health and wall-clock measurements do not affect gates.

## REQ-REPORT-9878-PUBLISH
Owned tests must assert milestone=2026.12.834, task_id=exp9878-gsmplus-logits-b,
and exact integer experiment_id=9878 before canonical publication.
Publish results/experiment_9878_v834_gsmplus_logits_b.json with authenticated
features/raw-pairs/runtime/work references, rows, per_unit_rows, required
schema fields and complete_positive_v834_gsmplus_logits_b or
complete_disqualified_v834_gsmplus_logits_b. Replay must reject rehashed
identity, shard, evidence, feature or verdict drift. Reserve 1200 seconds for
verification and 300 for publication within the 4800-second process cap.
Leave older modules and ops/traceability reconciliation files unchanged.
