# V848 ARC-Challenge admission

Admission checks frozen public evidence. It does not measure detection accuracy.
The evaluator vault stays closed during admission and replay.

## Requirements

- REQ-V848-AI2SCIENCE-ADMISSION-1: Authenticate Exp10062, Exp10066, and Exp10067 with pinned SHA256 hashes.
  Reject private paths before reads, including resolved symlink targets.
  Require 900 unique item IDs and question hashes across two ordered 450-item shards.
  Require official TRAIN360, CAL240, and TEST300 source splits.
- REQ-V848-AI2SCIENCE-ADMISSION-2: Recompute all 90 retained raw pairs in float64.
  Require maximum absolute error at most 1e-12 across retained numerical families.
  Check raw hashes, shapes, top-k values, terminal normalizers, and finite values.
- REQ-V848-AI2SCIENCE-ADMISSION-3: Bind token traces and contiguous UTF-8 byte intervals to public answers.
  Preserve energy, probability, length, symmetric CGM, Semantic, Spilled, CORTEX, GURI, SHARS, and PACE features.
  Fit PACE covariance on TRAIN360 only.
  Derive BCEA, SCRC-I, and CTRC uncertainty ingredients without labels or risk certification.
- REQ-V848-AI2SCIENCE-ADMISSION-4: Publish hashed full, static, online, and token views.
  Use twelve online blocks of 30 TRAIN360 items with public answer-length strata.
  Publish primary JSON below 10 MB. Report zero label access and a closed evaluator vault.
- REQ-V848-AI2SCIENCE-ADMISSION-5: Gate only owned code and tests found through AST imports.
  Require 100.0% owned statement coverage with zero missing or excluded statements.
  Run pytest, ruff check, format check, strict mypy, and spec coverage.
  Require outside-checkout cold replay, unified adversarial verification, and strict row lint.
  Clean severity -1 and info severity 0 pass. Warning 1 and critical 2 fail.
  Reject tautology flags. Missing checks fail readiness.
  Run historical E2E-018, E2E-021, and the full Python suite after gates.
  Bound total health work to 300 seconds. Record failures and timeouts without gate votes.
- REQ-V848-AI2SCIENCE-ADMISSION-6: Publish exact task identity, seed, provenance, and measured clocks.
  Use experiment_id=10068, task_id=exp10068-ai2science-admission, milestone=2026.12.848, and random_seed=10068.
  Use gate_policy=current_milestone_only_v1 and a SHA256 reproducibility checksum.
  Declare no_model_load, MODEL_SPECS=[], and verifier_is_oracle=false.
  Include nonempty rows, per_unit_rows, gate_check_summary, and health_run.
  Initialize phase clocks at runner entry. Flush timestamped progress at each phase and every 15 raw pairs.
  Keep long calls observable every 45 seconds. Stop measurement before 3300 seconds.
  Finish verification and publication before 4800 seconds. Timing never decides readiness.

## Scenarios

- SCENARIO-V848-AI2SCIENCE-ADMISSION-1: Valid sealed shards pass. Duplicates, source drift, and private paths fail.
- SCENARIO-V848-AI2SCIENCE-ADMISSION-2: Tiny raw arrays reproduce retained values. Changed entropy or raw hashes fail.
- SCENARIO-V848-AI2SCIENCE-ADMISSION-3: Matched controls and symmetric margins preserve their formulas and feature dimensions.
- SCENARIO-V848-AI2SCIENCE-ADMISSION-4: Hashed views preserve all splits and online rows. Rehashed view tampering fails replay.
- SCENARIO-V848-AI2SCIENCE-ADMISSION-5: All four verifier branches run. Incomplete coverage and failed checks suppress readiness.
- SCENARIO-V848-AI2SCIENCE-ADMISSION-6: Outside-checkout replay passes valid evidence and rejects rehashed aggregate drift.

## Verification

Run `tests/python/test_v848_ai2science_admission_10068.py` through the owned runner.
The runner records executable checks and measured statement coverage before publication.
