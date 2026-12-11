# V851 RAGTruth QA Shard B logits

## Requirements

- REQ-V851-SHARDB-1: Authenticate Exp10104 and Exp10078 before model use.
  Select public QA rows 200:400 from the sealed 600-item roster.
  Keep annotation fields outside measurement evidence. Never open the evaluator vault.
  Require the frozen Qwen3.8-27B digest and the qualified C2 configuration.
- REQ-V851-SHARDB-2: Lease GPU1 for one model with CUDA_VISIBLE_DEVICES=1.
  Use L_pad=1024, n_batch=n_ubatch=512, n_ctx=2048, and flash_attn=True.
  Clear model memory before each pass. Run 400 collection forwards and two spot checks.
  Generate zero tokens. Access zero labels. Stop measurement within 3300 seconds.
  Stamp each telemetry row with milestone 2026.12.851 and exact task identities.
- REQ-V851-SHARDB-3: Retain answer token IDs and half-open UTF-8 byte offsets.
  Retain conditional and unconditional token log probabilities, entropy, and contrastive features.
  Retain top-five log probabilities and four adjacent rank gaps for each answer position.
  Compute g_r=logp_(r)-logp_(r+1) for ranks one through four.
  Use existing forward outputs. Run no extra forwards for rank gaps.
  Cite https://arxiv.org/abs/2612.12950. Make no attribution or detector efficacy claim.
- REQ-V851-SHARDB-4: Save twenty float32 raw logit pairs with SHA256 references.
  Require zero spot-check error and zero atomic checkpoint resume difference.
  Bind checkpoints to item order and work contents. Reject corruption and gaps.
  Keep vectors in hashed sidecars. Keep primary JSON below ten million bytes.
  Cold replay must authenticate evidence and rebuild retained reductions without model loading.
- REQ-V851-SHARDB-5: Use gate_policy=current_milestone_only_v1.
  Gate owned files and existing tests that directly import changed modules through Python AST inspection.
  Require passing owned tests, strict mypy, ruff, formatting, spec coverage, and cold replay.
  Require 100.0% owned statement coverage with zero exclusions.
  Use one verifier_check for clean -1, info 0, warn 1, and critical 2.
  Require zero verifier flags for completed schema controls across all three slice ranges.
  Require zero verifier flags for blocked_no_run schema controls.
  Nest slice_start, slice_end, and planned_forwards in shard_spec.
  Require row consistency. Use verifier_is_oracle=false.
- REQ-V851-SHARDB-6: Emit experiment_id=10109 and task_id=exp10109-ragtruth-qa-logits-b.
  Emit milestone=2026.12.851, integer random_seed=10109, and SHA256 reproducibility_checksum.
  Report honest verdicts, measured counts, provenance, rows, per_unit_rows, and gate receipts.
  Initialize phase_timings_s at runner entry. Retain timestamps and a hashed clock reference.
  Flush timestamps at phase boundaries and before and after slow calls.
  Emit a heartbeat within sixty seconds during long work.
  Run bounded historical health checks after gates. Limit health work to 300 seconds.
  Run `.venv/bin/pytest tests/python -q` once as health work. Record failures and timeouts.
  Health results and measured timing cannot change gates, verdicts, or readiness.
  Create only V851-owned files. Leave shared reconciliation files for the conductor.

## Scenarios

- SCENARIO-V851-SHARDB-1: Changed pins, annotations, token slices, and invalid C2 settings fail admission.
- SCENARIO-V851-SHARDB-2: A complete collection uses exactly 402 forwards. Failures release the lease and model.
- SCENARIO-V851-SHARDB-3: Split UTF-8 bytes retain exact offsets. Rank gaps match sorted vocabulary log probabilities.
  Additive logit shifts preserve gaps. Conditional and unconditional vectors retain separate values.
- SCENARIO-V851-SHARDB-4: Resume restores token traces and features exactly. Corrupt or reordered checkpoints fail.
  Archived logits rebuild features and rank gaps. Rehashed aggregate changes fail cold replay.
- SCENARIO-V851-SHARDB-5: Completed ranges 0:200, 200:400, and 400:600 have zero verifier flags.
  A blocked payload has blocked_no_run substrate and zero verifier flags.
  Clean and info-only verifier reports pass. Warning, critical, timeout, and invalid reports fail.
- SCENARIO-V851-SHARDB-6: Tests assert identity, checksum, size, strict imports, and 100.0% owned statement coverage.
  Health failures leave readiness unchanged. Real script-path replay works outside the checkout.
