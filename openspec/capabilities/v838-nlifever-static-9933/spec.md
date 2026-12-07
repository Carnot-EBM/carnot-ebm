# V838 NLI-FEVER prospective static heads

## REQ-NLIFEVER-9933-AUTH
Authenticate Exp9926, Exp9927, Exp9932 and nine retained fitted-head authorities
using pinned SHA256 references. Reject duplicate cids, identity drift, feature
misalignment and protocol drift. Preserve all upstream files.

## REQ-NLIFEVER-9933-ISOLATION
Decode only individual TRAIN360 and CAL240 annotation records, 600 unique items.
Reject TEST300 requests before opening the vault. Freeze all heads, transforms,
OOF temperatures and threshold sequences before the first CAL240 record decode.
Hashing vault bytes authenticates custody; it does not decode TEST annotations.

## REQ-NLIFEVER-9933-FIT
Fit nine TRAIN360 heads with five cid-disjoint out-of-fold temperatures.
The primary is localized_contrastive_energy; the fair control is
probability_length_rich. Include combined_rich, temporal_bipartite_energy,
temporal_bipartite_prob_control, kan_tsl_energy, svgp_kan_energy,
legacy_raw_energy and length_only. The temporal energy arm uses the canonical
11-feature summary plus seven authenticated additions. Its probability control
uses the matched probability-length block plus seven probability additions.
Preserve ten zero-shot heads from nine authorities byte-equivalent as JSON values.

## REQ-NLIFEVER-9933-CERT
Use untouched CAL240 only. Lane A reports multiplicity-corrected CP, mixture
betting and Hoeffding. Lane B1 uses primary-first FST-CP, frozen TRAIN quantiles
0.15:0.05:0.90, delta=.05, alpha=.10, n_min=29; .20/.40 are diagnostic.
Stop each fixed sequence at its first failure. Lane B2 reports group-conditional
CP diagnostics across three evidence-length tertiles with simultaneous bounds,
DS-CP proximity-weighted residual ranks, and sequential CSA-inspired e-processes
on the TRAIN-frozen threshold grid. Lane B3 reports marginal-loss e-closure.
Paper adaptations state their assumptions and do not claim established target
exchangeability, semantic entropy production, RLVR validity or TEST efficacy.
Sources: https://arxiv.org/abs/2512.05156,
https://arxiv.org/abs/2608.18115, https://arxiv.org/abs/2607.24562,
https://arxiv.org/abs/2510.05566, https://arxiv.org/abs/2605.20270,
https://arxiv.org/abs/2610.35821.

## REQ-NLIFEVER-9933-SEAL
Seal portable fitted_heads.json, full_predictions.json (900 by 19), and
prediction_seal.json by SHA256 before TEST300 evaluation. Replay must recompute
fits, predictions and aggregates, rejecting rehashed tampering. Publish exact
integer experiment_id=9933, task_id=exp9933-nlifever-prospective-energy,
milestone=2026.12.838. No top-level numeric TAUTOLOGY aliases.

## REQ-NLIFEVER-9933-GATES
Readiness uses current_milestone_only_v1. All owned and importing tests, 100%
owned statements with zero exclusions, ruff check/format, strict mypy, spec
coverage, AST importer discovery, outside-checkout replay, adversarial severity
zero and strict verdict-row lint must run. Missing, duplicate or failed checks
fail readiness. A bounded post-gate repository pytest health run records every
failure and timeout but never changes readiness. Initialize clocks at runner
entry; append disjoint measured monotonic spans. Report timings without gating.

## SCENARIO-NLIFEVER-9933-TAMPER
Forbidden roles, duplicate cids, changed source hashes, mutated parameters,
rehashed predictions and aggregate drift fail closed.

## SCENARIO-NLIFEVER-9933-CLI
The CLI fits and seals before gates, then runs bounded health and publishes.
It emits flushed phase boundaries and heartbeats. It loads no generator and
leaves TEST300 labels unopened. Measurement has a 3300-second safety deadline.
