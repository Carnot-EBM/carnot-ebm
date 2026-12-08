# V842 ACL prospective energy decisions (Exp9987)

## Scope

Fit CPU decision heads on Exp9986 admitted frozen logits. Generator weights
are provenance only. Keep TEST300 labels and spans private. This capability
certifies sealed predictions, not detection efficacy on TEST300.

## Requirements

- **REQ-ACL-9987-AUTH**: Authenticate Exp9986, Exp9980 and the V842 contract;
  bind 840 unique contexts and their TRAIN300/CAL240/TEST300 roles. Reconstruct
  the original 16 energy and 14 probability columns for portable transfers.
  Load 12 unchanged heads from all 11 retained passed authorities Exp9958,
  9933, 9920, 9907, 9894, 9881, 9868, 9838, 9825, 9812 and 9799. Include
  README localized and combined heads and summarization localized head.
- **REQ-ACL-9987-ISOLATION**: Project TRAIN300/CAL240 annotations from the
  authenticated training parquet before conversion to Python/JSON values. The
  evaluator vault contains TEST only and remains unopened. Reject TEST, empty
  and mixed-role requests before opening the annotation source.
  Freeze all parameters, temperatures and candidate cuts before CAL access.
  Count TEST300 label and span access as zero. Record authorized item IDs.
- **REQ-ACL-9987-FIT**: Fit ten item heads: localized_contrastive_energy,
  probability_length_rich, cgm_semantic_energy, cgm_prob_control, touckan_energy,
  kan_tsl_energy, svgp_kan_energy, combined_rich, legacy_raw_energy, length_only.
  Use five context-disjoint TRAIN300 OOF folds for temperature selection.
  Use the same learner and six pooling operators for paired CGM arms.
  Fit three TRAIN300 token heads for energy, probability/entropy and their union;
  map character spans through UTF-8 to half-open answer byte offsets.
- **REQ-ACL-9987-CAL**: Calibrate Lane A SAFER/SCoRE/SCRC, Lane B1 pure CAL240
  primary-first FST-CP (.15 start quantile, .05 delta, minimum 29 at alpha .10;
  .20/.40 diagnostic), and verify nesting at all alphas on all 840 items.
  Calibrate Lane B2 answer-length-tertile HG-CRC, proximity DS-CP, CSA, CLIFT,
  120 faithful CAL item-null CiteGuard BH/BY and context-maximum token/span
  BH/BY sensitivity. Calibrate Lane B3 marginal-loss e-closure. State sampling
  and dependence assumptions; do not claim target coverage or TEST efficacy.
- **REQ-ACL-9987-AUDIT**: Seal cumulative prefix energy/probability sums and
  drift and input-side token predictability with explicit input token matches.
  Treat SHARS [2606.03628](https://arxiv.org/abs/2606.03628) as motivation for
  drift diagnostics; no rejection sampling is run. Yamada and Arase
  [2608.15804](https://arxiv.org/abs/2608.15804) motivate input evidence
  alignment; use frozen conditional predictability and exact input token
  matches as a diagnostic adaptation, not their trained masked encoder.
  TOUCKAN [2610.29909](https://arxiv.org/abs/2610.29909) uses bounded inner
  branches and polynomial outer maps, with no tractable moment claim.
- **REQ-ACL-9987-SEAL**: SHA256-bind fitted_heads.json, token_heads.json,
  item/token predictions and prediction_seal.json before any TEST evaluation.
  Include target model provenance, exact task identity, gate policy, enum verdict,
  honest limits, rows, per_unit_rows, timestamps and runner-entry append-only
  disjoint monotonic phase spans. Cold replay must refit and reject rehashed drift.
- **REQ-ACL-9987-GATES**: Gate only on owned code and every AST-discovered
  importing test; require 100.0% statements with zero missing or excluded lines,
  ruff, format, strict direct-import mypy, spec traceability, cold replay,
  adversarial verification and strict row lint. Unified verifier accepts only
  loaded clean (-1) or info (0), no warnings/critical flags, no timeout and exit
  0/1; reject warning (1) and critical (2). Missing checks fail closed.
  Run `.venv/bin/pytest tests/python -q` once after gates, bounded at 600s;
  retain all failures/timeouts and logs in health_run without affecting gates.
  Timings are measurements, not accuracy gates. Stop measurement at 3300s.

## Scenarios

- **SCENARIO-ACL-9987-TAMPER**: Reject source identity, alignment, parameter,
  prediction, seal, checksum and aggregate drift, including rehashed tampering.
- **SCENARIO-ACL-9987-CLI**: Run real entrypoint, outside-checkout replay,
  all owned gates, then bounded repository health, then atomic publication.

## Reconciliation

Implementation and test status are recorded in the results artifact. The
conductor owns ops and BMAD reconciliation for this task.
