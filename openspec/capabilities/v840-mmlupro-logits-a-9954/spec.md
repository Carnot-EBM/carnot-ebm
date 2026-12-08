# V840 MMLU-Pro Shard A — Exp9954

## Requirements

- REQ-MMLUPRO-9954-1-AUTH: Authenticate frozen Exp9774 runtime, Exp9940 public roster and model/native hashes; admit exactly public items 0:300. Never read evaluator labels, including symlink aliases.
- REQ-MMLUPRO-9954-2-COLLECT: Exclusively lease physical GPU1, preserve retained environment, flash attention, float32 CUBLAS, disabled graphs and n_batch=512; explicitly use n_ctx=512 and logits_all=True. Collect 600 label-free teacher-forced forwards and two separately counted deterministic spot forwards; generate zero tokens.
- REQ-MMLUPRO-9954-3-ARCHIVE: Archive 30 float32 conditional/unconditional pairs, 300 feature rows and answer-token energy, free-energy, margin, spilled-energy, NLL and entropy traces with authenticated cold CPU replay.
- REQ-MMLUPRO-9954-4-PARITY: Authenticate diagnostic Exp9942 sha256:02c41b3b7999911e95ce07d22158c817cdaf2671069c0e87e56bcade133b5862 and its feature/trace sidecars. Compare all 300 ordered features and traces; reject structure/identity/nonfinite drift, require maximum numeric absolute difference <=1e-12 and spot_check_max_abs_logit_error == 0.0. Diagnostic verdict does not gate this run.
- REQ-MMLUPRO-9954-5-OPS: Use a clock initialized at runner entry and append-only disjoint monotonic spans. Emit task-linked GPU telemetry, explicit monitor availability, concurrent_model_count=1 and runner_selection=single_gpu_leased_gpu1. Flush progress at every phase, native call boundary, 25 items and at least every 60 seconds; stop measurement by 3300 seconds.
- REQ-MMLUPRO-9954-6-GATES: Require owned pytest plus every AST-discovered test importer, 100.0 percent statements with zero exclusions, ruff, formatting, strict mypy, spec references, outside-checkout replay, unified adversarial predicate and strict verdict-row lint. Unified verifier accepts non-timeout exit 0/1 with at least one loaded report, int(max_severity)<=0 and exclusively info flags; reject warning, critical, crash, timeout and malformed evidence. Gates use current_milestone_only_v1. Run the bounded full tests/python health suite after gates, recording failures/timeouts without affecting readiness.
- REQ-MMLUPRO-9954-7-PUBLISH: Publish exact integer experiment_id=9954, task_id=exp9954-mmlupro-logits-a, milestone=2026.12.840 and all requested schema fields with evidence-derived positive/disqualified readiness. Keep retained code and conductor unchanged; reconciliation is owned by the conductor.

## Scenarios

- SCENARIO-MMLUPRO-9954-1-AUTH: Altered source, roster, token alignment, direct label path or symlink label path fails before inference.
- SCENARIO-MMLUPRO-9954-1-COLLECT: A complete mocked collection exercises all 300 items, 602 total calls, raw-pair archiving, exact spot replay, parity and lease cleanup.
- SCENARIO-MMLUPRO-9954-1-FEATURES: Analytic logits verify all feature families and answer-token traces.
- SCENARIO-MMLUPRO-9954-1-FAILURE: Native, environment, device and deadline failures retain evidence and release leases.
- SCENARIO-MMLUPRO-9954-1-PUBLISH: Artifact identity is explicitly tested before canonical publication; tampered authenticated sidecars fail CPU replay.
- SCENARIO-MMLUPRO-9954-1-PARITY: Diagnostic hashes, structural drift, nonfinite values and numerical differences are tested independently of its historical verdict.
- SCENARIO-MMLUPRO-9954-1-VERIFIER: Clean severity -1 exit 0 and info-only severity 0 exit 1 pass; severity 1/2, malformed reports, timeout and crashes fail closed.
