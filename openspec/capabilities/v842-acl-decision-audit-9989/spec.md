# V842 sealed ACL item/span decision audit

## REQ-ACL-9989: authenticated one-shot custody

Authenticate Exp9980, Exp9986, Exp9987 item/token seals and Exp9988 online
seals, rosters, frozen heads and referenced payloads before evaluator IO.
Record a monotonic authentication event strictly before an exclusive durable
opening receipt. Read TEST300 labels and character spans once. Retain authenticated
outcomes for crash recovery and cold replay; never reopen the evaluator.
Source annotations used by the original stratified sampler are prior exposure,
not an independent natural-prevalence sample. Do not claim otherwise.

### SCENARIO-ACL-9989: custody and tamper

Public authentication cannot read evaluator bytes. Unauthenticated, duplicate,
altered and mismatched openings fail closed. Synthetic fixtures exercise all IO.

## REQ-ACL-9989-1: prespecified item science

Use N=300 independent contexts, 10,000 paired bootstrap draws, seed 9980,
tie-correct AUROC and control-minus-treatment Brier. Both primary lower CI95
bounds must exceed zero for a positive primary result. Report wins, losses and
nulls honestly for localized_contrastive_energy versus probability_length_rich,
symmetric CGM, TOUCKAN versus KAN-TSL, combined-rich, every retained transfer,
summarization versus README transfer, and matched shifted online controls.
Report official-test/disjoint and frozen answer-length tertiles without
using subgroup observations to select a primary analysis.
The requested 78/222 split disagrees with authenticated Exp9980's 79/221;
retain all 300 contexts, report actual counts and expose the discrepancy.

## REQ-ACL-9989-2: span and calibration science

Every one of 300 rows carries item metrics and gold UTF-8-aligned token/span
metrics. Report AUROC, average-precision AUPRC, fixed 8-token-window coverage
F1 and exact contiguous span F1 at frozen probability 0.5, and CiteGuard window
BH Span-FDR diagnostics at alpha .10/.20 with BY sensitivity and empirical FDP.
Bootstrap contexts, not tokens. Apply sealed Pure-CAL240 primary-first FST-CP
at .10/.20/.40 and report nesting, HG-CRC, DS-CP, CSA, CLIFT and e-Closure.
Keep conditional risk distinct from marginal loss. No target exchangeability
or FDR guarantee is established by this selected cohort.

Evaluate the sealed lexical input-evidence alignment and conditional
predictability diagnostics inspired by Yamada/Arase (arXiv:2608.15804), fixed
margin perturbation stability motivated by GURI (arXiv:2610.19996), and sealed
cumulative prefix drift motivated by SHARS (arXiv:2606.03628). Declare that
masked-encoder weights, GURI candidate-vector identities, and SHARS generation
interventions are unavailable; these are descriptive adaptations, not replications.

## REQ-ACL-9989-3: immutable Mycelium meta-update

Consume Exp9963 by sha256:a4aa3797d6fa32e905db918ac2f3cb1bc8f5be6ffb610348944ab240030e88fc
read-only. Append ACL with no refitting, yielding overall k=12/N=3500 and
grounded long-form synthesis k=3/N=900 (dialogue, summ, acl). Recompute
DerSimonian-Laird pooled AUROC/Brier deltas and leave-one-benchmark-out
sensitivity overall and within the three-benchmark regime. Preserve the
interval-width variance approximation and shared-domain dependence caveats.

## REQ-ACL-9989-4: current milestone gates and publication

Pin experiment_id=9989, task_id=exp9989-acl-decision-audit and milestone=2026.12.842.
All artifacts identify target_model, no_model_load, MODEL_SPECS=[], and
verifier_is_oracle=false. gate_policy=current_milestone_only_v1. Gate owned
pytest plus AST-discovered importing tests, 100.0% statements without exclusions,
ruff, formatting, strict direct-import mypy, spec coverage, cold replay,
adversarial verification and row consistency. Accept a verifier only when loaded,
not timed out, max severity <=0, zero warning/critical counts, every flag info,
and exit code 0 or 1. Test clean -1, info 0, warning 1 and critical 2.

Only after gates, run bounded historical E2E and `.venv/bin/pytest tests/python -q`
as health (combined hard timeout <=600s); record every failure and timeout with
no effect on gates or science. Emit all required result fields, honest closed-enum
verdicts, append-only measured runner-entry monotonic phases and explicit UTC
task timestamps/clock reference. Print flushed boundaries and child heartbeats.
Stop measurement by 3300s; process safety limits are distinct from science gates.
Do not change older files, conductor, ops or traceability; reconciliation is external.
