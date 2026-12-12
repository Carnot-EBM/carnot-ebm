# V852 MMLU Shard A logits

## REQ-V852-MMLU-SHARDA-1
Authenticate Exp10118 public rosters and Exp10078 runtime bytes before collection.
Check all GGUF and native library hashes. Never open label or evaluator files.
Use only Shard A rows 0:300. Keep the evaluator vault closed.

### SCENARIO-V852-MMLU-SHARDA-1
Reject changed hashes, labels, reordered rows, changed token spans, and changed runtime settings.

## REQ-V852-MMLU-SHARDA-2
Use exclusive GpuLease on GPU1 and the frozen C2 runtime.
Clear model memory before each pass. Pad inputs to 1024 tokens.
Use n_batch=512, n_ubatch=512, n_ctx=2048, flash attention, and all logits.
Require the four qualified CUDA environment values. Generate no tokens.
Run 600 item forwards and two canary forwards. Stop measurement by 3300 seconds.

### SCENARIO-V852-MMLU-SHARDA-2
Record 602 forwards and exact canary parity. Release the model and lease after failure.
Stamp each telemetry row with milestone 2026.12.852 and the task identity.
Store the canary error as a measured value with its comparison and evidence reference.

## REQ-V852-MMLU-SHARDA-3
Compute top-five log probabilities and four adjacent rank gaps from existing logits.
Use temperatures 0.5, 1.0, and 2.0 for energy and entropy stability summaries.
Define logZ=logsumexp(z/T), F=-T*logZ, U=-sum(p*z), and C=Var_p(z)/T^2.
Keep token vectors and item means. Mark these as logit partition proxies.
Fes uses attention spectra. This task does not extract attention spectra or claim detector performance.
References: https://arxiv.org/abs/2612.12950, https://arxiv.org/abs/2509.10753, https://arxiv.org/abs/2606.19404.

### SCENARIO-V852-MMLU-SHARDA-3
Compare proxies with direct softmax calculations and extreme-logit controls. Require no extra forwards.

## REQ-V852-MMLU-SHARDA-4
Save 30 conditional and unconditional float32 NPY pairs, at each tenth item.
Commit complete item checkpoints with atomic writes and authenticated input bindings.
Reject changed or missing checkpoint records. Require zero resume difference.
Keep the primary JSON below 10 MB. Store full vectors in hashed sidecars.

### SCENARIO-V852-MMLU-SHARDA-4
Resume interrupted work and replay archived features without loading a model.
Reject changed summaries, arrays, references, and checkpoint identities.

## REQ-V852-MMLU-SHARDA-5
Use gate_policy=current_milestone_only_v1. Gate only owned files and AST import consumers.
Require all owned tests, strict types, lint, spec checks, and 100.0 percent owned statement coverage.
Require zero adversarial flags and strict row lint success for completed and blocked payloads.
Use one verifier predicate for clean, info, warning, and critical reports.
Run the full Python suite once after gates, with a 300-second bound.
Record all health failures and timeouts. Health results never change readiness.

### SCENARIO-V852-MMLU-SHARDA-5
Assert exact identities, integer seed 10122, SHA256 checksum, telemetry stamps, and both substrate classes.
Reject missing gates. Test all four verifier severity branches and cold replay.

## REQ-V852-MMLU-SHARDA-6
Initialize clocks at runner entry. Report phase durations without timing assertions.
Flush timestamps at phase boundaries, before and after slow calls, and every 15 items.
Use a heartbeat during slow calls. Write long files in chunks of at most 200 lines.
Keep planned slice and forward counts only inside shard_spec.
Publish positive, blocked, or disqualified results from measured evidence. Never hide upstream blocks as partial.

### SCENARIO-V852-MMLU-SHARDA-6
Check completed and blocked schemas, clocks, progress, bounded workers, and primary size.
Do not push changes. Leave shared modules and conductor scripts unchanged.
