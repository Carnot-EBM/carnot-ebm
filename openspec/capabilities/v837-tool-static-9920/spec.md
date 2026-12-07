# V837 tool-output prospective static heads

## REQ-REPORT-9920-AUTH
Authenticate Exp9919 admission, Exp9914 public cohort/protocol/custody, Exp9913
contract, and all eight retained transfer authorities by SHA256. Admit exactly
900 ordered, instance-disjoint and context-disjoint tool-output items. Read no
TEST300 annotations or spans; decode only individual TRAIN360/CAL240 records.

## REQ-REPORT-9920-ISOLATION
Reject empty, mixed-role and TEST300 annotation requests before opening the
vault; retain an ordered TRAIN fit, frozen parameters, CAL certification audit.

## REQ-REPORT-9920-FIT
Fit eight TRAIN360 item heads with five instance-disjoint OOF temperatures and
freeze nine unchanged source-calibrated transfers from eight authorities.
Freeze all heads, transforms and OOF threshold sequences before decoding CAL240.
Use seed 9920; retain each fold's training and validation membership.

## REQ-REPORT-9920-TOKEN
Fit exactly four TRAIN360 token heads: six temporal energy features, six
symmetric temporal probability features, their twelve-feature union, and the
legacy two-feature energy ablation. Align character spans through UTF-8 byte
offset overlaps. Validate admitted centered five-token means/maxima and
population z-scores, including clipped boundaries and constant sequences.
References: https://arxiv.org/abs/2608.18115,
https://arxiv.org/abs/2608.15804, https://arxiv.org/abs/2602.18671.
These are finite feature adaptations, not reproductions of those papers.

## REQ-REPORT-9920-CERT
Seal Lane A SAFER/SCoRE/SCRC, B1 Primary-First Pure-CAL240 FST-CP with
q_start=.15, n_min=29, alpha=.10, delta=.05, and diagnostic secondary arms/alphas;
B2 covariate-proximity weighted DS-CP diagnostic, categorical 80-item CFC-PAC,
CiteGuard item-null ranks, pooled faithful CAL windows and per-document BH/e-BH;
B3 marginal e-Closure. Retain V836 per-item-max diagnostic and its 1/121 floor.
Use fixed eight-token windows including final short windows. The p-to-e map is
TRAIN-frozen e(p)=.5/sqrt(p). Report pooled and per-document families separately,
with family_size=W_doc for every document. Establish neither token independence
nor window exchangeability; BH requires independence/PRDS and e-BH requires
valid null e-values. Proximity weights are a diagnostic adaptation of
https://arxiv.org/abs/2510.05566, not known density ratios or a coverage theorem.

## REQ-REPORT-9920-SEAL
Before TEST release, hash fitted_heads.json and full_predictions.json covering
all 900 items, all 17 item arms and all four token arms. Publish exact identity
experiment_id=9920 (integer), task_id=exp9920-tool-prospective-energy,
milestone=2026.12.837, zero generator inference, 600 label accesses confined to
TRAIN360/CAL240, frozen parameter hashes, all lane summaries, and access audit.
Cold replay must refit authenticated public operands and reject rehashed drift.

## REQ-REPORT-9920-GATES
Readiness gates only current owned code and every importing test. Require real
owned pytest, 100% statement coverage with zero exclusions, ruff, formatting,
strict mypy, spec coverage, AST importer inventory, outside-checkout replay,
adversarial max_severity=0 and strict row lint. Missing checks fail closed.
Use gate_policy=current_milestone_only_v1 on all readiness artifacts. Run one
bounded full Python health suite after gates; record failures/timeouts with
affects_gate=false. Retain durable wall/monotonic timestamps and disjoint spans;
latency never gates. Measurement safety cap 3300s; total safety cap 4800s.

## SCENARIO-REPORT-9920-TAMPER
Reject changed identity, protocol, roles, repeated instances, nonfinite or
misaligned temporal operands, forbidden annotations, changed frozen heads,
predictions, seals, or aggregate summaries even after rehashing.

## SCENARIO-REPORT-9920-CLI
Direct script execution and outside-checkout verification work without an
ambient checkout PYTHONPATH; tests exercise publication and both verdict paths.

Status: specification and tests precede implementation; verification receipts
and generated artifact carry final implementation status. Ops and traceability
reconciliation belongs to the conductor under the task's stop rule.
