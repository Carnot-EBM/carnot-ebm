# V846 Code-agent prospective energy (Exp10040)

## Requirements

- **REQ-REPORT-10040-AUTH**: Authenticate pinned Exp10033/10034/10039,
  public static and token views, sealed independent context roles and all fourteen
  retained head authorities. Preserve all 510 items in TRAIN180/CAL150/TEST180
  order. Authenticate the unchanged SHA256 of every retained authority and head.
- **REQ-REPORT-10040-ISOLATION**: Authorize only exact public TRAIN180 or CAL150
  roster rows before selecting Arrow annotations and converting them to Python.
  Validate answer/context identity. TEST180 labels/spans and the evaluator vault
  stay unopened even though TEST180 shares the training parquet. Audit 330 label
  and span accesses, zero TEST180 accesses, and freeze all learning before CAL.
- **REQ-REPORT-10040-FIT**: Seed 10040 fits ten TRAIN180 item heads: localized
  contrastive energy, probability length rich, symmetric CGM semantic energy and
  probability control, TOUCKAN, KAN-TSL, SVGP-KAN, combined rich, legacy raw
  energy and length only. Fit every transform within five context-disjoint folds,
  select OOF temperatures, then refit TRAIN180. Freeze candidate quantiles
  .20 through .90 before CAL. Fifteen zero-shot transfer heads from fourteen
  authorities retain their original parameters and temperatures exactly.
  Fit token contrastive energy, token probability entropy and token combined
  heads only on TRAIN180 spans aligned from character to UTF-8 byte offsets.
- **REQ-REPORT-10040-CAL**: Pure-CAL150 minimum-support primary-first FST-CP
  uses n_min=29, q_start=.20, delta=.05, alpha=.10/.20/.40 and first-failure
  stopping. Primary alpha .10 alone is confirmatory. Seal predictable clipped
  Kelly Betting e-CRC, empirical Bernstein and Hoeffding phase diagrams pinned
  to Kotte 2606.29054v2 (v3 supersedes it), length-tertile HG-CRC, proximity
  DS-CP, CSA, CLIFT and marginal-loss e-Closure with their actual assumptions.
  SLICE 2610.13855 uses positive frozen scores and disjoint CAL pairs; shared
  full-CAL target ratios have no sequential product guarantee.
- **REQ-REPORT-10040-FDR**: CAL150 faithful contexts provide independent units;
  use context maxima of token scores as conservative null references for tokens
  and fixed eight-token windows. Seal discrete CiteGuard BH/BY, deterministic
  ID-seeded whole-tie-block Smoothed-CT (2611.27315), and conformal e-values
  (2509.13130 / 2610.13855) followed by e-BH at q=.10/.20. A positive score
  g=exp(8*p), fixed before CAL, yields e=(n+1)*g/(g+sum(g_null)); do not use
  inverse p-values as e-values or multiply reused CAL factors. Record e-BH's
  step-up threshold m/(q*k), decisions, null support and score rule. Dependence,
  stratified selection and the fixed pseudo-random seed do not establish the
  papers' sampling assumptions. No achieved FDR or TEST efficacy claim.
- **REQ-REPORT-10040-SEAL**: Hash fitted item/token heads, all policies,
  all label-free predictions and distinct blinded TEST180 item/token sidecars.
  Exact typed identity: experiment_id=10040, task_id=
  exp10040-codeagent-prospective-energy, milestone=2026.12.846, random_seed=10040;
  canonical SHA256 reproducibility_checksum and all requested artifact fields.
  Runner entry initializes UTC/monotonic clocks before scientific imports;
  append disjoint phase timings, preserve sidecar provenance and heartbeat every
  45s. No model load or generator update. Stop measurement by 3300s.
- **REQ-REPORT-10040-GATES**: current_milestone_only_v1 gates require actual
  owned pytest plus every AST consumer test, 100.0% owned statements without
  exclusions, ruff check/format, mypy strict, spec coverage, outside-checkout
  numerical refit, unified adversarial verification and strict row lint before
  canonical publication. Clean (-1/0/[]) and info-only (0/1/info flags) pass;
  warning/critical, empty or missing checks and timeouts fail closed. Bounded
  historical E2E and full tests/python health run occur after gates, record all
  failures/timeouts and affects_gate=false; health never changes scores.

## Scenarios

- **SCENARIO-REPORT-10040-TAMPER**: Reject source, role, parameter, prediction,
  provenance and aggregate drift even when an attacker recomputes JSON hashes.
- **SCENARIO-REPORT-10040-CLI**: Runner executes fit, seal, owned gates, cold
  replay, artifact gates, bounded health and atomic publication in that order.
- **SCENARIO-REPORT-10040-EDGE**: Test sparse, empty, all-wrong/all-correct CAL,
  tied scores, permutation-stable smoothing and e-BH zero/all discoveries.

## Validation and scope

Direct CLI and outside-checkout refit are the applicable artifact E2E checks.
No pre-existing shared Python module, research conductor, generator weights or
TEST annotations change. Ops/status/traceability reconciliation belongs to the
conductor by the task's explicit stop-when-done instruction.
