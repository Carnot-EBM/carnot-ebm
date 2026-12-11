# V849 Zero-Shift Chunked-1024 Runtime

This check uses frozen Q4_K_M weights. CPU fp32 means CPU float32 compute
on those same quantized weights. It does not mean unquantized model weights.
No evaluator labels or generated tokens are used.

## REQ-V849-C2-RUNTIME-1
Authenticate public RAGTruth Data2txt TRAIN240 prompts and frozen model bytes.
Use 100 unique inputs with 512 < conditional length <= 1024. Keep C2 at
L_pad=1024, n_batch=n_ubatch=512, n_ctx=2048, FlashAttention on, fp32 CUDA
compute, graphs off, physical GPU1, and an exclusive GpuLease.

## REQ-V849-C2-RUNTIME-2
Run 200 canary forwards, 60 forwards across three fresh processes, and 40
short paired C2/C0 forwards. Clear native state before every pass. Reverse
pass order in one repeat process. Require finite, non-collapsed outputs,
zero OOM, exact repeat and isolation parity, and exact short C2/C0 parity.
Stamp every telemetry row with milestone 2026.12.849 and current task identity.

## REQ-V849-C2-RUNTIME-3
Audit eight real long inputs with 16 forwards each on C2, C3, and CPU.
Retain full answer-prediction vocabulary logits. Report pooled Pearson r,
top1 token agreement, and maximum absolute logit difference against CPU
for each GPU runtime. Also report direct C2/C3 differences. Require C2
pooled CPU r >= 0.99. CPU must have no GPU offload or CUDA compute buffers.

## REQ-V849-C2-RUNTIME-4
Keep planned counts only inside run_spec. Gate only owned code and AST
importers. Require unit tests, 100.0% owned statement coverage with no
exclusions, ruff, strict mypy, spec references, verifier, row lint, and cold
replay. Test clean, info, warn, and critical verifier branches. Test both
full completed and blocked schemas with the real adversarial verifier.

## REQ-V849-C2-RUNTIME-5
Keep primary JSON below 10 MB. Hash sidecars and the complete artifact.
Cold replay runs outside checkout on CPU, with a 30 second safety cap;
it must check all logit sidecar hashes and recompute pooled results from
sealed per-unit sufficient statistics. Do not gate on elapsed
time. Include task clocks, phase timings, identity, per-unit rows, health
receipts, and current_milestone_only_v1 on all readiness artifacts.

## REQ-V849-C2-RUNTIME-6
Print flushed UTC progress at boundaries and before and after long calls.
Keep a heartbeat at most 60 seconds apart. Stop measurement by 3300 seconds
and keep the full runner inside 4800 seconds. Preserve partial receipts and
report a blocked or null result if evidence is incomplete. Run the full
Python suite once as a bounded health run after gates, with no score effect.

## Scenarios
- SCENARIO-V849-C2-RUNTIME-1: Public source and runtime identity checks reject drift.
- SCENARIO-V849-C2-RUNTIME-2: Live workers reset state and bind telemetry to V849.
- SCENARIO-V849-C2-RUNTIME-3: Independent operands expose repeat and CPU differences.
- SCENARIO-V849-C2-RUNTIME-4: Complete and blocked schemas pass the real verifier.
- SCENARIO-V849-C2-RUNTIME-5: Changed sidecars or aggregates fail cold replay.
- SCENARIO-V849-C2-RUNTIME-6: Deadlines and subprocess errors preserve honest output.
