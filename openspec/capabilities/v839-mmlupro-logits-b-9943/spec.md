# V839 MMLU-Pro Shard B logits (Exp9943)

## Requirements

- REQ-MMLUPRO-9943-1: Authenticate Exp9774 and Exp9940 and read only the hashed public roster, items 300:600. Reject direct and symlinked label paths before access. Validate exact public fields, unique question/item IDs, TRAIN360/CAL240 roles, Shard B, and aligned answer spans.
- REQ-MMLUPRO-9943-2: Acquire exclusive GPU1 GpuLease. Use retained gpu1_fa_fp32_nographs_nb512 environment, flash attention, n_batch/n_ubatch=512, logits_bll, and the task-requested n_ctx=512. Record the explicit override from Exp9774 n_ctx=2048. Authenticate frozen Q4_K_M weights and native libraries. Clear native memory for each padded pass. Generate no tokens.
- REQ-MMLUPRO-9943-3: Collect 300 conditional and 300 unconditional forwards and retain thirty float32 T+1 answer-logit pairs at global indices 300,310,...,590. Repeat the first conditional/unconditional pair for exact determinism validation; disclose these two validation forwards separately from the 600 collection forwards. No feature-only GPU passes.
- REQ-MMLUPRO-9943-4: Compute float64 answer-token contrastive energies, free energy -logsumexp(z), top-1/top-2 margins, consecutive-step spill E_tok(t)-M(t+1), and both entropy/NLL traces from the same pre-softmax vocabulary logits. Retain penultimate answer-predicting row free energy and margin; disclose that no hidden-layer activation or semantic clustering is measured. Include the post-answer normalizer from the same pass.
- REQ-MMLUPRO-9943-5: Preserve task-linked GPU utilization, used/free MB, watts, temperature, UUID, monitoring availability, one concurrent model, and single_gpu_leased_gpu1. Initialize phase clock at runner entry; journal closed disjoint monotonic spans append-only. Heartbeat at most every 45 seconds. Release leases and retain failures.
- REQ-MMLUPRO-9943-6: Gate only owned code plus importing tests. Require 100.0 percent statements with zero exclusions, pytest, ruff, format, strict mypy, spec references, outside-checkout cold replay, adversarial exit zero/flagged_count zero/all max_severity<=0, and strict verdict-row lint. Missing checks fail. Timing is measurement only. Run the repository suite once after gates with a safety timeout and affects_gate=false; retain all failures/timeouts.
- REQ-MMLUPRO-9943-7: Before canonical publication, test exact integer experiment_id=9943, task_id=exp9943-mmlupro-logits-b, milestone=2026.12.839. Publish all required fields, authenticated sidecars, current-work receipt, gate_policy=current_milestone_only_v1, checksum, and honest positive/disqualified readiness. Never modify V838 sources, conductor, ops or traceability files.

## Scenarios

- SCENARIO-MMLUPRO-9943-1: Public roster and model/native/config tampering fail before GPU inference; label symlinks are refused.
- SCENARIO-MMLUPRO-9943-2: A deterministic fake native model exercises all 300 items, 602 disclosed calls, archive/replay and phase journaling; deadline/load/forward/config/device failures retain partial receipts and release the model.
- SCENARIO-MMLUPRO-9943-3: Constant logit shifts change energy and preserve entropy/margins; spill uses the next same-pass row. Rehashed trace/raw/identity drift fails cold replay.
- SCENARIO-MMLUPRO-9943-4: Missing or failed owned checks disqualify; historical health failures cannot affect readiness. Adversarial severity -1 with zero flags passes, while flags/nonzero exit fail.

## Validation

Owned pytest with Coverage.py (zero exclusions), ruff check and format --check, mypy --strict, scripts/check_spec_coverage.py, outside-checkout --verify, scripts/adversarial_verify.py --json and scripts/verdict_row_consistency_lint.py --strict. Applicable E2E is live collection plus outside-checkout replay and tamper rejection. Historical pytest tests/python -q is a single bounded post-gate health run.

## Implementation status

Specified before tests and implementation; final artifact carries executable validation evidence.

The required numeric spot_check_max_abs_logit_error=0.0 can trigger an informational flag in the unchanged adversarial verifier. Preserve the zero, record the flag, and disqualify under the strict zero-flag policy. Never hide or convert the measurement to bypass this gate.
