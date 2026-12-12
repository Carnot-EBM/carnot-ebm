# V854 MuSR admission

## Requirements

- REQ-V854-MUSR-ADMIT-1: Authenticate Exp10141 and Exp10145 with fixed SHA256 pins. Read public evidence only.
- REQ-V854-MUSR-ADMIT-2: Admit 300 unique narratives. Preserve TRAIN120, CAL90, TEST90, token IDs, and byte spans.
- REQ-V854-MUSR-ADMIT-3: Recompute all 30 float32 audit pairs with independent float64 reducers. Require error at most 1e-12.
- REQ-V854-MUSR-ADMIT-4: Publish hashed feature views for HalluField, Fes, TECP, rank gaps, and SHIFT-JEV.
  Use frozen logits. Set attention_spectra_used=false. Disclose each proxy limit. Do not read labels or open the vault.
- REQ-V854-MUSR-ADMIT-5: Gate owned files and direct AST import consumers only. Require 100% owned statement coverage.
  Run strict types, lint, spec checks, cold replay, row lint, and unified severity checks.
  Accept clean and info-only verifier reports. Reject warning and critical reports.
  Record a repository health run after gates. Cap that run at 120 seconds. Never use health results for readiness.
  Record task identity, clocks, integer seed, SHA256 checksum, rows, and per_unit_rows.
  Keep the primary JSON below 10 MB. Report time without timing assertions.

## Scenarios

- SCENARIO-V854-MUSR-ADMIT-1: Valid pinned receipts pass. Changed receipts, seals, and private paths fail before admission.
- SCENARIO-V854-MUSR-ADMIT-2: All public identities and splits pass. Duplicate narratives and changed token spans fail.
- SCENARIO-V854-MUSR-ADMIT-3: All 30 raw pairs pass float64 replay. Changed raw values or feature values fail.
- SCENARIO-V854-MUSR-ADMIT-4: Hashed views preserve all items. Rehashed false features fail semantic cold replay.
- SCENARIO-V854-MUSR-ADMIT-5: All owned gates pass with 100% statements. Health failures cannot change the admission score.

## Validation

Run `tests/python/test_musr_admission_10146.py` with owned statement coverage and zero exclusions.
Run the Exp10146 CLI with `JAX_PLATFORMS=cpu` and `--date 20261212`.
Run cold replay from outside the checkout. Run strict artifact row lint.
The conductor owns ops and traceability reconciliation for this task.
