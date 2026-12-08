# V842 ACL Shard C frozen logits (Exp9985)

## REQ-ACL-9985-1: Authenticate before admission
Pin Exp9980, its public roster, Exp9981, its canonical qualified configuration,
the frozen Q4_K_M weights and native libraries by SHA256 before GPU admission.
Use only public items [560:840]. Reject annotation fields and label/vault paths,
including symlink targets. Retokenize sealed prompts and answer boundaries.

## REQ-ACL-9985-2: Exactly two independent forwards per item
Use the unmodified Exp9981 L_pad=1024 GPU1 configuration with an exclusive
GpuLease. Clear recurrent and KV memory before every teacher-forced pass.
Collect 280 items and exactly 560 forwards, with no generation or label access.
Persist each completed item. Release the model and lease on failure.
Archive every tenth item (orders 560, 570, ..., 830): 28 float32 pairs.
Spot checks compare saved arrays against the exact in-memory arrays; maximum
absolute error must be zero. They perform no extra forwards. Runtime determinism
is inherited from authenticated Exp9981, not remeasured by these archive checks.

## REQ-ACL-9985-3: Replayable token traces
Retain T+1 logit rows for T answer tokens to compute next-step spilled energy.
Save half-open UTF-8 answer byte offsets, even across split multibyte characters.
Retain contrastive token energy, vocabulary free energy, top1/top2 margins,
spilled energy, entropy and candidate grounding log-probability gain.
Retain top-k token IDs, probabilities, logit margins and conditional/unconditional
set overlap and margin change. Retain answer predictability conditioned on input.
Also retain a label-free CONCOR-style contrastive candidate-versus-competitor
margin. These are logit diagnostics, not trained paper detector reproductions.

Yamada and Arase require a trained masked-output encoder for learned input
alignment (https://arxiv.org/abs/2608.15804). These logits support conditional
predictability and context gain, not learned source-span alignments.
GURI uses trained token-identity representations
(https://arxiv.org/abs/2610.19996); top-k traces are inputs for a later detector.
CONCOR uses labeled candidate pairs (https://arxiv.org/abs/2611.30460).
The label-free competitor here is the highest conditional non-answer token.
Vocabulary free-energy diagnostics preserve the existing shard convention;
semantic clustering and hidden-layer Semantic Energy are not measured
(https://arxiv.org/abs/2508.14496). Spilled energy uses consecutive normalizers
(https://arxiv.org/abs/2602.18671). All diagnostics reuse the same two passes.
SHA256-bind sidecars, code, sources, raw arrays and the task clock. Cold replay
recomputes archived features and rejects changed identities, offsets and hashes.

## REQ-ACL-9985-4: Current milestone gates
Use gate_policy=current_milestone_only_v1. Gate only owned code and every AST
identified existing test importing it. Require owned pytest, zero-exclusion
100.0% owned statement coverage, ruff, format, strict direct-import mypy,
spec references, cold replay, adversarial verification and strict row lint.
Unified verifier_check passes iff loaded, not timed out, max_severity <= 0,
warning_count=critical_count=0, all flags informational, and exit code is 0 or 1.
Unit-test clean (-1), info (0), warning (1), critical (2), malformed and timeout.
Health runs after all gates: run .venv/bin/pytest tests/python -q once with a
hard cap of 600 seconds. Record all output, failures and timeouts. Health never
changes readiness, verdict or scores. Timing measurements never decide gates.

## REQ-ACL-9985-5: Honest artifact and operational provenance
Every JSON data artifact declares target_model, milestone 2026.12.842,
task_id exp9985-acl-logits-c, experiment_id 9985 and the gate policy.
Publish the required schema with rows and per_unit_rows, readiness and checks,
explicit task-linked GPU telemetry, availability and runner identity.
Use runner_selection=single_gpu_leased_gpu1 and concurrent_model_count=1.
Start monotonic clocks at CLI entry. Append disjoint phase/subphase intervals
without revising closed intervals. Record task_timestamps and a hashed
 task_clock_reference. Print flushed progress before/after each phase, model
load, forward and verification call, every 20 items and at least every 60 seconds.
Stop measurement at 3300 seconds from runner entry. Preserve incomplete evidence
with a blocked verdict for an upstream blocker and disqualified for owned failure.
Only positive, circular_positive, null, blocked, disqualified and partial are valid
verdict classes. Readiness establishes collection integrity, not detector quality.

## Scenarios
- SCENARIO-ACL-9985-1: Changed public roster or configuration fails before model load.
- SCENARIO-ACL-9985-2: A forward error retains checkpoints and releases GPU1.
- SCENARIO-ACL-9985-3: Split UTF-8 tokens retain exact contiguous byte intervals.
- SCENARIO-ACL-9985-4: Warning and critical verifier reports fail; clean and info pass.
- SCENARIO-ACL-9985-5: CPU replay recomputes all 28 archives without GPU work.
- SCENARIO-ACL-9985-6: Health failure cannot change a passing owned reduction.
