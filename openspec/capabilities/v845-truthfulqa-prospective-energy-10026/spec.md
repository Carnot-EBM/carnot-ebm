# V845 TruthfulQA prospective energy heads (Exp10026)

## Requirements

- **REQ-REPORT-10026-AUTH**: Authenticate pinned Exp10019/10020/10025 receipts,
  admitted public static/token views, sealed roles, and all thirteen positive
  upstream head authorities. Preserve independent question identities and exact
  TRAIN300/CAL216/TEST300 order across 816 items. Reject source/hash/schema drift.
- **REQ-REPORT-10026-ISOLATION**: Select only explicitly authorized TRAIN300 or
  CAL216 Arrow rows before Python annotation decoding. Validate question/answer
  identity against the admitted public roster. Never open the evaluator vault or
  decode TEST300 labels, alternate answers, or taxonomy. Record exactly 516 label
  accesses, their roles and IDs, zero TEST accesses, and an unopened evaluator.
- **REQ-REPORT-10026-FIT**: Fit ten item arms with seed 10026. Fit all transforms
  within each of five question-disjoint TRAIN300 folds; choose temperatures from
  OOF logits. Refit on all TRAIN300. Freeze heads, OOF temperatures, ascending
  .15-.90 quantile candidate cuts, and five most frequent TRAIN categories before
  CAL216 annotations are decoded. Copy fourteen transfer arms from thirteen
  authorities byte-equivalently without changing calibration or parameters.
- **REQ-REPORT-10026-CAL**: For alpha .10/.20/.40 seal Pure-CAL216 fixed-sequence
  Clopper-Pearson (delta .05, n_min 29, stop at first failure), deterministic
  predictable clipped-Kelly e-CRC and Hoeffding/empirical-Bernstein frontiers.
  Pin Kotte to arXiv:2606.29054v2 (v3 supersedes its phase-diagram treatment).
  Include per-candidate evidence, scarcity and bound-reversal diagnostics; never
  assert universal finite-sample dominance. Alpha .10 on the primary head is the
  sole confirmatory hypothesis; other lanes/arms/alphas remain diagnostics.
- **REQ-REPORT-10026-LANES**: Seal HG-CRC with adversarial/non-adversarial and
  TRAIN-frozen category groups, proximity DS-CP, CSA, two-polarity CLIFT, and
  e-Closure at all three alphas. Retain each method's actual risk and assumptions.
  SLICE uses a frozen positive residual score, disjoint CAL observation/reference
  pairs and Eq.8 normalized ratios. Full-CAL test candidate ratios are marginal
  diagnostics; reusing CAL does not establish a sequential test martingale.
  Selected-cohort exchangeability, null simulation and deployment guarantees are
  unestablished; never claim TEST efficacy or conditional selective risk from
  e-Closure's marginal wrong-submission loss.
- **REQ-REPORT-10026-SEAL**: Write hashed fitted_heads.json and
  sealed_test300_predictions.json for Exp10028/10029/10030. Include all 24 arms,
  raw scores, probabilities and frozen decisions, with no labels. Canonical JSON
  must carry exact integer experiment_id=10026, task_id=
  exp10026-truthfulqa-prospective-energy, milestone=2026.12.845, integer
  random_seed=10026, SHA256 reproducibility checksum and all requested fields.
  Record runner-entry UTC/monotonic origins, append-only adjacent disjoint phase
  spans, runner identity and no-model-load provenance. Heartbeat every 45 seconds.
- **REQ-REPORT-10026-GATES**: Gates use current_milestone_only_v1, complete owned
  tests plus AST consumers, 100.0% statements with zero exclusions, ruff check and
  format, strict mypy, spec coverage, outside-checkout numerical refit, adversarial
  verifier and strict verdict-row lint. Clean and info-only reports pass; warnings,
  criticals, missing checks, missing coverage and timeouts fail closed. Run one
  bounded repository health suite plus applicable historical artifact E2E after
  gates; record commands, failures and timeouts with affects_gate=false.

## Scenarios

- **SCENARIO-REPORT-10026-TAMPER**: Source, role, code, head, prediction or claim
  mutations, even with a recomputed checksum, fail independent reconstruction.
- **SCENARIO-REPORT-10026-CLI**: Runner entry starts the clock before heavy imports;
  fit, seal, owned gates, cold replay, artifact gates, bounded health and atomic
  publication execute in that order. Measurement stops by 3300 seconds.
- **SCENARIO-REPORT-10026-EDGE**: Sparse/all-wrong/all-correct CAL, ties, empty
  accepted sets and failed prefixes produce finite evidence and honest abstention;
  alpha relaxations never reduce accepted fixed-sequence prefixes.

## Validation and scope

The direct CLI and fresh outside-checkout refit are the applicable artifact E2E.
Historical E2E checks are health only. No shared module, V844 reference, generator,
research conductor, reconciliation documentation, or TEST evaluator is modified.
