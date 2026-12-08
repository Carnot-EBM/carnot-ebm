# V839 MMLU-Pro Shard C logits (Exp9944)

## Requirements

- REQ-REPORT-9944-AUTH: Authenticate Exp9774 and Exp9940 public roster receipts. Use only items 600:900 (300 TEST300 Shard C items). Reject evaluator-label paths before reading or hashing. Never access evaluator labels.
- REQ-REPORT-9944-COLLECT: Lease GPU1 exclusively; preserve the retained environment, flash attention, float32 compute, disabled graphs, L_pad=512 and n_batch=512. Use the task-required n_ctx=512 override, recorded alongside the original n_ctx=2048. Clear native memory before each pass. Run 600 collection forwards plus two separately counted deterministic check forwards. Generate zero tokens. Stop measurement within 3300 seconds from runner entry.
- REQ-REPORT-9944-FEATURES: Compute answer-token contrastive energy, free energy -logsumexp(z), top1-minus-top2 margin, consecutive-step spilled energy and conditional/unconditional entropy in float64 from existing T+1 output-logit rows. Add no feature-only GPU passes. This archives logit diagnostics, not full sampled semantic clustering from arXiv:2508.14496.
- REQ-REPORT-9944-ARCHIVE: Save 30 float32 conditional/unconditional pairs at indices 600,610,...,890, feature and token trace sidecars with SHA256 receipts, and verify exact deterministic repeat error zero. Outside-checkout CPU replay authenticates and recomputes every saved pair without weights or labels.
- REQ-REPORT-9944-OPS: Emit task-linked telemetry, explicit monitor availability, one concurrent leased model, runner identity and append-only disjoint monotonic phase spans starting at runner entry. Heartbeat long calls; retain partial failure evidence and release the lease.
- REQ-REPORT-9944-GATES: Gates use current owned code and all importing tests only: 100.0 percent statements, zero exclusions, pytest, ruff, format, strict mypy, spec coverage, cold replay, adversarial exit zero/flagged_count zero/every max_severity <= 0, strict row lint. Absent checks fail. Run bounded repository health afterward with affects_gate=false and record failures/timeouts independently. Timing is a measurement, never a readiness threshold.
- REQ-REPORT-9944-PUBLISH: Publish experiment_id integer 9944, task_id exp9944-mmlupro-logits-c, milestone 2026.12.839, gate_policy current_milestone_only_v1 and a checksum. Own tests assert identity before publication. Readiness describes collection integrity only.

## Scenarios

- SCENARIO-REPORT-9944-AUTH: Hash drift, symlinked label paths, changed roster identity or answer alignment are rejected.
- SCENARIO-REPORT-9944-COLLECT: A complete mocked dual-pass run archives 300 rows, 30 pairs and zero-error deterministic checks.
- SCENARIO-REPORT-9944-FEATURES: Small known logits independently verify free-energy, top-two margin, spill and entropy alignment.
- SCENARIO-REPORT-9944-FAILURE: Environment, device, load, identity, native-forward and deadline failures retain evidence and close the lease.
- SCENARIO-REPORT-9944-ARCHIVE: Rehashed semantic tampering, changed raw bytes, trace gaps and source/code drift fail replay.
- SCENARIO-REPORT-9944-PUBLISH: Owned gates and cold replay precede canonical publication; repository health cannot change readiness.

## Verification

Run the owned test file with Coverage.py config disabled, all owned statements included, zero exclusions, then owned lint/type/spec checks. Run the live runner and its outside-checkout replay, adversarial verifier and strict row lint. Run `.venv/bin/pytest tests/python -q` once with a time limit as repository health. The conductor reconciles ops and traceability documents.
