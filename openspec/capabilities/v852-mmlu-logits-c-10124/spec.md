# MMLU Shard C logits

## Requirements

- REQ-V852-MMLU-SHARDC-1: Authenticate Exp10118 public items 600:900 and the Exp10078 C2 runtime.
  Reject labels, changed roster bytes, runtime drift, and GGUF hash drift. Keep the evaluator vault closed.
- REQ-V852-MMLU-SHARDC-2: Lease GPU1 exclusively. Clear memory before each padded dual pass.
  Use 1024 padded tokens, 512 batch tokens, and zero generated tokens. Stop measurement by 3300 seconds.
- REQ-V852-MMLU-SHARDC-3: Compute top-five rank gaps and multi-temperature logit summaries without extra passes.
  Use temperatures 0.5, 1.0, and 2.0. Report entropy, energy, free energy, and heat capacity proxies.
  State formulas. These proxies do not reproduce full paper methods or prove scientific efficacy.
- REQ-V852-MMLU-SHARDC-4: Retain thirty float32 dual-pass pairs and atomic item checkpoints.
  Verify exact canary logits and zero checkpoint replay difference. Authenticate sidecars during cold replay.
- REQ-V852-MMLU-SHARDC-5: Gate only owned files and direct AST consumers. Require complete owned statement coverage.
  Require strict types, lint, spec links, zero verifier flags, and strict row lint.
  Place planned slice and forward counts only inside shard_spec. Keep primary JSON below ten million bytes.
  Stamp GPU telemetry with milestone 2026.12.852. Test completed and blocked schemas.
- REQ-V852-MMLU-SHARDC-6: Flush timestamped progress at phase boundaries and every fifteen items.
  Retain task clocks, integer seed 10124, task identity, checksums, and runner identity.
  Run bounded repository health after gates. Health results never alter readiness.

## Scenarios

- SCENARIO-V852-MMLU-SHARDC-1: Valid public inputs pass. Changed hashes, labels, and reordered records fail.
- SCENARIO-V852-MMLU-SHARDC-2: A complete run records 602 forwards. Failures close the model and lease.
- SCENARIO-V852-MMLU-SHARDC-3: Small known logits match analytic rank gaps and temperature partition formulas.
- SCENARIO-V852-MMLU-SHARDC-4: Atomic resume preserves features. Cold replay rejects changed archives and records.
- SCENARIO-V852-MMLU-SHARDC-5: Completed and blocked payloads pass both artifact CLIs. All severity branches are tested.
- SCENARIO-V852-MMLU-SHARDC-6: Gate receipts precede bounded health. Missing checks fail readiness.

## Authenticated inputs

- Exp10118: sha256:25134d4b92c026dc6009086be664c5dad98c0c5b50ae0274ebd9af685d06d418.
- Public roster: sha256:5aca2564d48c9520a85db5b0f95526e3f8eb2167f5bb3074f1ec5c30a5af7439.
- Shard C: sha256:62efe4b340257c6d325637410a74bf793c64d4a82b37adf258833bf8a62ba04e.
- Exp10078: sha256:e65650af6f3311284f2046f54c47fc395d50eb50ee1bfcb1b3c682ac6026dba2.
- GGUF: sha256:7e78da5d7e3ae28d178121f58646953305f3e5bd3cb46f4a75584e8b6c6fe169.

## Status

Implementation is complete. The result artifact records collection and gate status.
The conductor owns ops and traceability reconciliation.
Canary error uses a measured-value record with its evidence reference. This distinguishes byte equality from prediction accuracy.
Checkpoint replay keeps its scalar measured difference. Both measurements must equal 0.0.
Reject labels in public rosters. Require all four qualified CUDA environment settings.
Keep every planned count inside shard_spec. Retain measured invocation counts in runtime evidence.
