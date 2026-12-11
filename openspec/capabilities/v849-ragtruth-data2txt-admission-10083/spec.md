# V849 RAGTruth Data2txt admission

This task checks public frozen logits. It does not measure detector accuracy.
The TEST180 evaluator vault stays closed during admission and replay.

## Requirements

- REQ-V849-RAG-ADMIT-1: Authenticate Exp10076 and Exp10080 through Exp10082 with pinned SHA256 hashes. Bind all 600 unique item and source IDs to three ordered 200-item shards. Require zero missing items, duplicates, and label reads. Reject private paths and their symlink targets before any read. Preserve sealed TRAIN240, CAL180, and TEST180 roles.
- REQ-V849-RAG-ADMIT-2: Cold-recompute all 60 raw float32 logit pairs with float64 reducers. Check raw hashes, shapes, token identities, finite values, top-k values, entropy, and same-pass terminal normalizers. Require max_abs_recompute_diff <= 1e-12.
- REQ-V849-RAG-ADMIT-3: Bind token traces to contiguous half-open UTF-8 answer byte intervals. Derive localized energy, probability and length controls, symmetric CGM energy and probability, Semantic-Energy, Spilled-Energy, CORTEX, GURI, SHARS, PACE, and causal Yamada-Arase predictability diagnostics. Fit PACE on TRAIN240 only. Add CAELUM epistemic, aleatoric, and matchability proxies with explicit formulas. These proxies do not run semantic ensembles or conformal calibration. Reference: https://arxiv.org/abs/2611.10738.
- REQ-V849-RAG-ADMIT-4: Publish hashed full, static, online, and token view sidecars. Use eight online blocks of 30 TRAIN240 items with public answer-length strata and a one-block label delay. Keep the primary JSON below 10 MB. Preserve all public traces and declare zero model loads and zero generated tokens.
- REQ-V849-RAG-ADMIT-5: Gate only owned files and AST-discovered direct importers. Require pytest, ruff, format, mypy --strict, spec coverage, outside-checkout cold replay, adversarial verification, and strict row lint. Require 100.0% owned statements with no missing or excluded lines. Verifier severities -1 and 0 pass; 1 and 2 fail. Missing checks and tautology flags fail. Run the full Python suite once as post-gate health work with a total cap of 300 seconds. Record health failures and timeouts without changing readiness.
- REQ-V849-RAG-ADMIT-6: Publish experiment_id=10083, task_id=exp10083-ragtruth-data2txt-admission, milestone=2026.12.849, integer random_seed=10083, and a SHA256 reproducibility checksum. Include gate_policy=current_milestone_only_v1, verdict_class, rows, per_unit_rows, gate_check_summary, health_run, phase_timings_s, task_timestamps, task_clock_reference, runner_identity, and target_model. Declare inference_substrate_class=no_model_load, MODEL_SPECS=[], and verifier_is_oracle=false. Flush timestamped progress at phase, raw recomputation, subprocess, and file chunk boundaries. Timing is a report, except process safety limits.

## Scenarios

- SCENARIO-V849-RAG-ADMIT-1: Valid sealed public shards pass. Changed source IDs, missing items, duplicates, private paths, and symlinks fail.
- SCENARIO-V849-RAG-ADMIT-2: Tiny raw pairs reproduce all retained values. Changed entropy, raw bytes, dtype, or shape fails.
- SCENARIO-V849-RAG-ADMIT-3: Matched controls, symmetric margins, TRAIN-only PACE, and CAELUM proxy formulas remain finite and correct.
- SCENARIO-V849-RAG-ADMIT-4: Hashed views retain the sealed splits and online rows. Rehashed view edits fail replay. Large token sidecars do not enlarge the primary artifact.
- SCENARIO-V849-RAG-ADMIT-5: All four verifier branches run. Failed checks, absent checks, or incomplete coverage suppress readiness. Health results have no gate vote.
- SCENARIO-V849-RAG-ADMIT-6: Real outside-checkout CLI replay accepts valid evidence and rejects rehashed aggregate edits. Published identity, seed, checksum, size, clocks, strict typing, and measured owned coverage pass.

## Verification

Run the owned experiment CLI with `--date 20261211`. The runner records all checks and coverage before it publishes the primary artifact. Ops and traceability reconciliation belongs to the conductor.
