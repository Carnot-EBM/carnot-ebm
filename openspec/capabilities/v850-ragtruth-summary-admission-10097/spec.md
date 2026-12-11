# V850 RAGTruth Summary admission

Admission checks frozen logits and public identities. It does not measure detector accuracy.
The TEST180 evaluator vault stays closed during admission and replay.

## Requirements

### REQ-V850-SUMM-ADMISSION-1

Authenticate Exp10090 and Exp10094 through Exp10096 with pinned SHA256 hashes.
Match all 510 item IDs across three ordered shards. Each shard has 170 unique items.
Reject duplicate items, duplicate sources, missing items, private paths, and private symlink targets.
Project approved public fields before feature work. Use no labels. Preserve TRAIN180, CAL150, and TEST180.

### REQ-V850-SUMM-ADMISSION-2

Cold-recompute all 51 raw float32 logit pairs with float64 reducers.
Check hashes, shapes, token identities, finite values, entropy, margins, and same-pass terminal normalizers.
Require maximum absolute error at most 1e-12.

### REQ-V850-SUMM-ADMISSION-3

Check contiguous half-open UTF-8 answer byte intervals for every token trace.
Derive localized contrastive energy, probability and length controls, symmetric CGM, Semantic Energy, Spilled Energy, and CORTEX diagnostics.
Add CAELUM matchability, SHARS prefix drift, TRAIN-only PACE, Yamada-Arase predictability, GURI margins, token energy, and entropy.
Add critical-token diagnostics inspired by https://arxiv.org/abs/2612.12952.
Compute positive backward changes in conditional NLL, conditional entropy, and contrastive token energy.
Compute positive backward decreases in the conditional top-two logit margin.
Set each first change to zero. Average absolute NLL and contrastive-energy changes over five trailing tokens.
Pool each diagnostic with the six shared operators. Sum their nonnegative values for the token attribution score.
These scores are label-free proxies. They do not reproduce trained classifier, SHAP, or LIME attribution.

### REQ-V850-SUMM-ADMISSION-4

Publish SHA256-hashed full, static, online, and token sidecars. Keep primary JSON strictly below 10 MB.
Use six online blocks of 30 TRAIN180 items. Balance public answer-length rank strata with one-block label delay.
Preserve all token features. Declare zero generated tokens, zero model loads, and zero label access.

### REQ-V850-SUMM-ADMISSION-5

Gate owned files and existing tests that directly import owned modules through AST inspection.
Run pytest, ruff, format, strict mypy, spec coverage, outside-checkout replay, adversarial verification, and strict row lint.
Require 100.0% owned statement coverage without exclusions. Missing checks fail readiness.
Accept verifier severities -1 and 0. Reject severities 1 and 2, missing counts, and tautology flags.
Run bounded repository health after gates. Record failures and timeouts. Health never changes readiness.
Report wall time without timing assertions. Stop measurement within 3300 seconds and publication within 4800 seconds.

### REQ-V850-SUMM-ADMISSION-6

Publish experiment_id=10097, task_id=exp10097-ragtruth-summary-admission, milestone=2026.12.850, and integer random_seed=10097.
Publish a SHA256 reproducibility checksum and gate_policy=current_milestone_only_v1.
Include verdict_class, rows, per_unit_rows, gate_check_summary, health_run, phase_timings_s, task_timestamps, and task_clock_reference.
Include runner_identity, target_model, inference_substrate_class=no_model_load, MODEL_SPECS=[], and verifier_is_oracle=false.
Flush timestamped progress at phase boundaries, around long calls, and within loops every 45 seconds.
Write files in chunks of at most 200 lines. Flush progress between chunks.

## Scenarios

- SCENARIO-V850-SUMM-ADMISSION-1: Valid public shards pass. Reordered, duplicate, missing, private, or changed identities fail.
- SCENARIO-V850-SUMM-ADMISSION-2: Raw pairs reproduce values. Changed bytes, entropy, dtype, shape, or energy fail.
- SCENARIO-V850-SUMM-ADMISSION-3: Exact critical-token formulas, symmetric margins, TRAIN-only PACE, and CAELUM proxies pass.
- SCENARIO-V850-SUMM-ADMISSION-4: Hashed views preserve splits and tokens. Rehashed feature edits fail replay.
- SCENARIO-V850-SUMM-ADMISSION-5: All verifier severities run. Failed gates suppress readiness. Health has no gate vote.
- SCENARIO-V850-SUMM-ADMISSION-6: Outside-checkout CLI replay checks identity, seed, checksum, clocks, size, and numerical evidence.

## Verification

Run the owned CLI with `--date 20261211`. Publish measured checks and coverage with the result.
The conductor reconciles ops and traceability files after this task.
