# MMLU Shard B logits

## Requirements

- REQ-V853-MMLU-B-1: Authenticate Exp10118 public items 300:600 and the Exp10078 C2 runtime.
  Reject labels, reordered items, runtime drift, and model hash drift. Keep the evaluator vault closed.
- REQ-V853-MMLU-B-2: Lease GPU1 exclusively for 602 live forwards. Clear memory before each padded pass.
  Use L_pad=1024, n_batch=512, n_ubatch=512, and n_ctx=2048. Generate zero tokens. Stop measurement by 3300 seconds.
- REQ-V853-MMLU-B-3: Compute top-five rank gaps and HalluField energy and entropy stability from retained logits.
  Use temperatures 0.5, 1.0, and 2.0. These logit proxies do not prove detector efficacy.
- REQ-V853-MMLU-B-4: Save thirty float32 pairs and atomic item checkpoints. Require zero canary and resume differences.
  Authenticate Exp10123 diagnostic evidence. Compare every feature, trace, and retained raw pair within 1e-12.
- REQ-V853-MMLU-B-5: Gate owned files and direct AST consumers. Require 100.0% statements without exclusions.
  Require strict types, lint, spec links, cold replay, unified verifier_check, and strict row lint.
  Accept clean and info-only verifier reports. Reject warning and critical reports. Never require zero flags.
  Keep planned counts inside shard_spec. Keep primary JSON below ten million bytes. Test completed and blocked schemas.
- REQ-V853-MMLU-B-6: Flush timestamped progress at boundaries and every fifteen items. Keep thirty-second heartbeats.
  Stamp all telemetry with milestone 2026.12.853. Keep seed 10133, task identity, hashes, clocks, and runner identity.
  Run bounded repository health after gates. Health results never change readiness. Use current_milestone_only_v1.

## Scenarios

- SCENARIO-V853-MMLU-B-1: Valid pinned inputs pass. Changed hashes, labels, and reordered public items fail.
- SCENARIO-V853-MMLU-B-2: A complete run records 602 forwards. Errors close the model and release the lease.
- SCENARIO-V853-MMLU-B-3: Known logits match rank gaps and temperature energy and entropy formulas.
- SCENARIO-V853-MMLU-B-4: Resume preserves features. Diagnostic parity rejects changed features, traces, and raw arrays.
- SCENARIO-V853-MMLU-B-5: Completed and blocked payloads pass artifact checks. Info-only reports pass with exit code one.
- SCENARIO-V853-MMLU-B-6: Gates precede bounded health. Missing gates fail readiness. All owned statements execute.

## Evidence

- Exp10118: sha256:25134d4b92c026dc6009086be664c5dad98c0c5b50ae0274ebd9af685d06d418.
- Exp10123: sha256:b89d27f2c6597d185a068f851036341c728778a58c3e256e0e77ffa59822580f.
- Shard B roster: sha256:bcebc20fb89f6351aef30fec7b02639d8920e99e8cc5c41474a4f664e2ea64b0.
- Rank gaps: https://arxiv.org/abs/2612.12950.
- HalluField proxies: https://arxiv.org/abs/2509.10753.

## Status

Implementation is complete. The result artifact records collection and gate status. The conductor owns ops and traceability reconciliation.
