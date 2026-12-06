# GSM-Plus V834 admission (Exp9880)

## Requirements

- REQ-REPORT-9880-AUTH: Authenticate pinned Exp9875 public roster, protocol,
  role seal and exposure inventory, and Exp9877/9878/9879 outputs and sidecars.
  Require exact milestone `2026.12.834`, integer experiment identities and task
  IDs `exp9877-gsmplus-logits-a`, `exp9878-gsmplus-logits-b`,
  `exp9879-gsmplus-logits-c`. Never open or hash evaluator labels, including
  through symlinks. Historical readiness scores cannot determine admission.
- REQ-REPORT-9880-RAW: Merge exactly 900 distinct items, questions and seed
  identities with 180 items per perturbation type. Preserve TRAIN450/CAL150/
  TEST300 and answer alignment under L_pad=512. Independently reduce all 90
  archived float32 dual-pass NPY pairs in float64; compare every energy,
  probability, length, token-potential and diagnostic field within 1e-12.
- REQ-REPORT-9880-VIEWS: Seal hashed static_view.json and
  online_stream_view.json containing no labels. STREAM450 uses TRAIN450 sorted
  by answer length then selection order in 15 causal delayed blocks of 30.
  Fit blocks are strictly earlier blocks; predict the whole block before label
  release. PACR uses OLS confidence slope against ascending normalized token
  position. CoLD inputs include answer/prompt length ratios and log1p(answer
  length); residual fitting remains unperformed and diagnostic only.
- REQ-REPORT-9880-GATES: Gate only owned implementation and its AST test
  importers. Require executed pytest, 100.0% statement coverage without exclusions,
  ruff check/format, strict mypy, spec coverage, outside-checkout cold replay,
  adversarial verifier max_severity=0 and strict verdict row lint. Missing checks
  fail. Run bounded repository pytest afterward; record failures and timeouts
  under health_run with affects_gate=false. Durations are measurements only.
- REQ-REPORT-9880-PUBLICATION: Before canonical publication assert exact integer
  experiment_id=9880, task_id=exp9880-gsmplus-admission and milestone=2026.12.834
  in owned tests. Publish all operator-required metadata, provenance, receipts,
  aggregate rows, checksum and gate policy current_milestone_only_v1. Replays
  reauthenticate sources, recalculate features and reject rehashed claims.

## Scenarios

- SCENARIO-REPORT-9880-AUTH: Changed hashes, wrong shard identities, altered
  bindings, vault references and mismatched public roles fail closed.
- SCENARIO-REPORT-9880-RAW: Duplicate/missing identities, tokens, tensor hashes,
  dtype, nonfinite values and any recomputation drift fail admission.
- SCENARIO-REPORT-9880-VIEWS: All static splits and causal online blocks retain
  public identities and diagnostic inputs without exposing evaluator labels.
- SCENARIO-REPORT-9880-GATES: Empty/failed checks or incomplete coverage fail;
  historical failures and measured durations never affect the gate.
- SCENARIO-REPORT-9880-PUBLICATION: CLI and replay preserve exact V834 identity
  and catch tampering before canonical publication.
