# V848 ARC-Challenge Shard B logits

## Requirements

- REQ-V848-AI2SCIENCE-LOGITS-B-1: Authenticate Exp10061, Exp10062, and Exp9774 by SHA256.
  Authenticate the public roster and its 450 ordered Shard B items.
  Require 900 unique public question identities and exact public fields.
  Reject evaluator paths before file access. Never open the TEST300 vault.
- REQ-V848-AI2SCIENCE-LOGITS-B-2: Lease GPU1 exclusively with GpuLease.
  Use frozen unsloth/Qwen3.8-27B-GGUF Q4_K_M and flash attention.
  Require model SHA256 7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169.
  Use L_pad=512, n_ctx=512, n_batch=512, and n_ubatch=512.
  Record the context change from the authenticated Exp9774 configuration.
  Run 900 collection forwards and two fresh spot forwards.
  Archive 45 hashed float32 NPY pairs at global indices 450,460,...890.
  Require zero spot error, generated tokens, and label accesses.
- REQ-V848-AI2SCIENCE-LOGITS-B-3: Commit each item through an atomic checkpoint.
  Authenticate checkpoint hashes, input bindings, ordered identities, and raw files.
  Require zero numeric difference after checkpoint reload.
  Store full features, token traces, raw manifests, and checkpoint references in hashed sidecars.
  Keep the primary JSON below 10 MB.
- REQ-V848-AI2SCIENCE-LOGITS-B-4: Store boundaries only inside shard_spec.
  Require shard_id=b, start=450, end=900, and item_count=450.
  Never emit top-level slice_start, slice_end, or requested_live_forwards.
  Avoid duplicate scalar counts. Emit total_live_forwards and raw_pair_count.
  Test complete production-count and blocked schemas with the real adversarial verifier.
  Require zero flags in both fixtures.
- REQ-V848-AI2SCIENCE-LOGITS-B-5: Start clocks before heavy imports.
  Initialize phase_timings_s at runner entry. Record UTC times and monotonic spans.
  Flush timestamped phase progress, native call boundaries, and every 25 items.
  Emit a heartbeat at least every 45 seconds.
  Stop measurement by 3300 seconds. Reserve time within the 4800-second cap.
  Report duration without timing assertions in tests.
- REQ-V848-AI2SCIENCE-LOGITS-B-6: Gate only owned code and AST-discovered importing tests.
  Require pytest, 100.0% owned statement coverage, zero exclusions, ruff, format, and strict mypy.
  Require direct helper imports, spec coverage, outside-checkout CPU replay, adversarial verification, and row lint.
  Accept clean and info-only verifier reports. Reject warnings, critical flags, missing evidence, and timeouts.
  Run bounded historical health checks after gates. Cap health work at 300 seconds.
  Record each health failure and timeout. Health never changes readiness.
  Publish experiment 10067, task exp10067-ai2science-logits-b, milestone 2026.12.848, and integer seed 10067.
  Include a SHA256 checksum, runtime evidence, telemetry, rows, per_unit_rows, and gate receipts.
  Use gate_policy=current_milestone_only_v1 and verifier_is_oracle=false.
  Use model_load_no_generation for completed collection and blocked_no_run before model invocation.
  Use blocked verdicts for upstream failures. Never classify upstream failures as partial.
  The conductor owns status, changelog, and traceability reconciliation.

## Scenarios

- SCENARIO-V848-AI2SCIENCE-LOGITS-B-1: Changed source hashes, fields, roles, tokens, or private paths fail authentication.
- SCENARIO-V848-AI2SCIENCE-LOGITS-B-2: A CPU fixture exercises 902 forwards, raw archives, exact spots, and lease cleanup.
- SCENARIO-V848-AI2SCIENCE-LOGITS-B-3: Interrupted checkpoints resume exactly. Rehashed evidence changes fail replay.
- SCENARIO-V848-AI2SCIENCE-LOGITS-B-4: Full-schema complete and blocked fixtures produce zero adversarial flags.
- SCENARIO-V848-AI2SCIENCE-LOGITS-B-5: Entry clocks, progress, phase records, and CPU replay work outside the checkout.
- SCENARIO-V848-AI2SCIENCE-LOGITS-B-6: Tests cover every owned statement and all four verifier severity branches.
