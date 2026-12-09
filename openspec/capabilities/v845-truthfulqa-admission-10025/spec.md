# V845 TruthfulQA admission (Exp10025)

Admission checks frozen public evidence. It does not measure detection accuracy.
The evaluator vault stays closed throughout admission and replay.

## Requirements

- REQ-REPORT-10025-CUSTODY: Authenticate the pinned Exp10020 and Exp10022–10024
  artifacts, public roster, role seal, shard rosters, manifests and public sidecars
  by SHA256. Reject private paths before hashing, including symlink targets.
  Require exactly 816 distinct item IDs and question hashes, exact ordered shard
  slices of 272 items, no overlap, and exact union coverage.
- REQ-REPORT-10025-RECOMPUTE: Independently reduce every retained raw logit pair
  in float64. Require 84 distinct manifest entries and a maximum absolute error
  of at most 1e-12 across energy, probability, entropy, top-k and symmetric CGM
  features. Preserve terminal normalizers and fail on nonfinite evidence.
- REQ-REPORT-10025-TRACES: Bind every token series and contiguous half-open UTF-8
  byte interval to its public answer. Require equal answer tokens across passes.
- REQ-REPORT-10025-FEATURES: Preserve localized_contrastive_energy,
  probability_length_rich and legacy raw energy. Derive matched energy and
  probability controls, symmetric cgm_semantic_energy and cgm_prob_control,
  Semantic-Energy, Spilled-Energy, CORTEX, GURI, SHARS, PACE and Configuration-Shift
  diagnostics aligned with V828–V844. Fit covariance using TRAIN300 only.
  Distinguish frozen-logit proxies from trained paper implementations.
- REQ-REPORT-10025-VIEWS: Publish hashed full, static TRAIN300/CAL216/TEST300,
  online STREAM300 and token trace views. Preserve the authority's sealed stream
  order and ten blocks of 30. Do not infer or open evaluator labels.
- REQ-REPORT-10025-GATES: Gate only current owned code and all AST-discovered
  importing tests. Run owned pytest with 100% statement coverage, zero exclusions,
  AST importer discovery, ruff check, ruff format check, strict mypy and spec
  coverage. Missing or unrun checks fail admission. Run outside-checkout cold
  replay, unified adversarial verification and strict verdict row lint before
  canonical publication. Clean and info-only verifier reports pass; warning,
  critical, missing counts, timeouts and invalid reports fail.
- REQ-REPORT-10025-PUBLICATION: Publish exact integer experiment_id=10025 and
  random_seed=10025, task_id=exp10025-truthfulqa-admission,
  milestone=2026.12.845, SHA256 reproducibility_checksum and
  gate_policy=current_milestone_only_v1. Include all required model, numerical,
  view, gate and health fields. Report label_access_count=0 and
  evaluator_vault_opened=false. Declare no_model_load and MODEL_SPECS=[].
  Start clocks at runner entry. Record disjoint append-only monotonic spans for
  launch, input_load, compute, owned_gates, cold_replay, artifact_gates,
  health_run and publication, with UTC timestamps and runner identity.
  Flush progress at phase boundaries and every 45 seconds during long work.
  Stop measurement before 3300 seconds and publication before 4800 seconds.
- REQ-REPORT-10025-HEALTH: After gates, run bounded historical E2E-018/E2E-021
  checks and `.venv/bin/pytest tests/python -q`. Record commands, passes,
  failures, timeout receipts and wall time under health_run, affects_gate=false.
  Health results and wall-clock duration never change readiness.

## Scenarios

- SCENARIO-REPORT-10025-CUSTODY: Valid authenticated shards cover the cohort.
  Duplicate IDs, question hashes, modified bytes, reordered manifests, private
  paths, token mismatch and byte interval changes fail closed.
- SCENARIO-REPORT-10025-RECOMPUTE: Tiny real .npy pairs reproduce all numerical
  families. Changed energy, entropy, top-k, CGM or raw hashes fail admission.
- SCENARIO-REPORT-10025-GATES: Explicit clean (-1/0/[]) and info-only
  (0/1/info flags) verifier reports pass. Warning (1) and critical (2) fail.
  Empty checks and incomplete coverage fail regardless of historical health.
- SCENARIO-REPORT-10025-REPLAY: Independent replay rebuilds all 816 rows and 84
  raw reductions. Rehashed aggregate or view tampering fails.

## Verification

Owned tests: `tests/python/test_v845_truthfulqa_admission_10025.py`.
The runner records executable checks and measured coverage before publication.
