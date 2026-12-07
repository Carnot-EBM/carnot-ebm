# V838 NLI-FEVER admission (Exp9932)

## REQ-REPORT-9932-CUSTODY
Authenticate pinned SHA256 Exp9927 and Exp9929–Exp9931 artifacts and their
explicit public sidecars. Reject label paths, including symlinks, before hashing
or opening them. Preserve the exact ordered 900-item public roster, unique cids,
three disjoint 300-item shards, sealed roles, claim tokens, and UTF-8 offsets.
No evaluator labels, model weights, inference, generation, or fitting are used.

## REQ-REPORT-9932-RECOMPUTE
Independently reduce all 90 archived float32 dual-pass NPY pairs over the full
vocabulary in float64. Compare every canonical item feature and all seven claim
trace arrays at absolute tolerance 1e-12. Include post-claim same-pass terminal
normalizers in token spill while preserving historical item spill semantics.
Authenticate NPY bytes and tensor hashes. Validate frozen features for all items.

## REQ-REPORT-9932-TEMPORAL
From frozen traces alone, derive seven additions per arm. Use every complete
contiguous three-token window; for claims shorter than three, use the whole
claim once. Pool those window means by maximum and mean. Population standard
deviation uses ddof=0; within-claim maximum z-score is zero for constant signals.
Energy additions in order: max_w3_delta_E_tok, mean_w3_delta_E_tok,
delta_D_ctx_peak, delta_D_ctx_mean, bipartite_entropy_production_mean,
grounding_energy_std, within_claim_z_max_delta_E.
Probability additions in order: max_w3_nll_cond, mean_w3_nll_cond,
max_w3_entropy_cond, mean_w3_entropy_cond, nll_cond_peak, nll_cond_std,
within_claim_z_max_nll_cond.
Entropy production is the signed mean(entropy_uncond_t - entropy_cond_t), in
nats, with no nonnegative clipping. It is a trace-derived proxy inspired by
https://arxiv.org/abs/2512.05156, not the paper's semantic transition metric.
Temporal pooling is inspired by https://arxiv.org/abs/2608.18115; no sequence
model or efficacy replication is claimed. Extend each frozen base arm with
exactly seven additions and publish additions separately for inspection.

## REQ-REPORT-9932-PUBLICATION
Publish hashed admitted_features.json with TRAIN360/CAL240/TEST300,
stream_view.json with twelve ordered blocks of thirty TRAIN items, and
temporal_bipartite_features.json with 900 aligned rows. Pin GGUF model metadata
SHA256 without opening weights. Exact identity: integer experiment_id=9932,
task_id=exp9932-nlifever-admission, milestone=2026.12.838. Record provenance,
checks, zero label access, and checksum. Start the monotonic clock at runner
entry and append closed, disjoint spans; never derive timings from file mtimes.
Cold replay outside the checkout authenticates code and rederives all claims
and sidecars. Rehashed tampering must fail. Publish canonical JSON only after
owned verification and the bounded health run.

## REQ-REPORT-9932-GATES
Readiness requires executed owned pytest plus every existing AST importer test,
100.0 percent owned statement coverage with zero exclusions, ruff, format,
strict mypy, spec coverage, outside-checkout cold replay, adversarial verifier
max_severity=0, and strict verdict-row lint. Missing checks fail closed.
Use gate_policy=current_milestone_only_v1. Historical/repository tests run once
after gates under a process timeout and record ran/passed/failed/timeouts,
failure details, wall_time_s, affects_gate=false. Health and measured timing
never alter readiness or verdict. Stop measurement within 3300 seconds.

## Scenarios
- SCENARIO-REPORT-9932-CUSTODY: hash, roster, cid, trace or token drift fails.
- SCENARIO-REPORT-9932-TEMPORAL: short/constant and signed traces are finite.
- SCENARIO-REPORT-9932-PUBLICATION: wrong identity and rehashed tampering fail.
- SCENARIO-REPORT-9932-GATES: a missing check disqualifies; health has no vote.

## Verification
Owned unit tests, full raw-pair cold replay, strict artifact checks, and bounded
repository health provide the applicable end-to-end checks for this no-model
admission. No training or hardware efficacy is asserted.
