# V840 sealed MMLU-Pro decision audit (Exp9960)

## REQ-MMLUPRO-9960-AUTH
Authenticate pinned Exp9940/9957/9958/9959, the static/transfer prediction seal,
frozen parameters and policies, online seal and checkpoint bytes, role identities,
and absence of TEST300 feedback before exactly one authenticated evaluator read.
The retained Exp9940 evaluator SHA256 is
4453cc1773b690ef806c2e21c1e0c15381615c0ca56cbda8116d113ac4e264b7.
Create an exclusive opening receipt before reading; persist only TEST300 outcomes.
Recovery and cold replay use this retained subset, never reopen the evaluator.

## REQ-MMLUPRO-9960-BOOTSTRAP
Use all 300 unique TEST300 question IDs, 10,000 shared paired replacement draws,
seed 9940, average-rank AUROC, Brier, and linear percentile CI95. Improvement is
AUROC(t)-AUROC(c) and Brier(c)-Brier(t). Primary localized_contrastive_energy
versus probability_length_rich scores positive iff BOTH CI95 lower bounds >0.
Report symmetric semantic_residual_energy vs semantic_residual_prob_control,
touckan_energy vs kan_tsl_energy, ten source regimes (eleven transfer heads),
PRMBench reasoning vs NLI-FEVER factual, and matched shifted online contrasts.
Emit all 300 per-unit rows and eight descriptive domain slices. Auxiliary
comparisons are descriptive and cannot rescue the primary joint endpoint.

## REQ-MMLUPRO-9960-CAL
Evaluate only frozen Pure-CAL240 policies on TEST300: primary-first alpha=0.10
FST-CP (delta=.05, q_start=.15, n_min=29), Multi-Alpha acceptance nesting,
eight-domain HG-CRC, DS-CP sets, CSA betting grid, polarity-aware CLIFT, e-Closure,
and lane A. Separate conditional risk from marginal wrong-submission loss.
CAL certification is never selected or changed using TEST outcomes. Selected
class-balanced data do not establish exchangeability or target guarantees.

## REQ-MMLUPRO-9960-GATES
Use current_milestone_only_v1. Discover every test importing owned modules.
Require passing owned pytest with 100.0% statements and zero exclusions, AST
importer check, ruff, format, strict mypy, spec coverage, outside-checkout cold
replay, unified adversarial verifier and strict row lint before publication.
Unified verifier passes iff not timed out, exit in {0,1}, nonempty loaded reports,
max severity <=0 and every flag has severity info. Accept clean severity -1 /
exit 0 and info severity 0 / exit 1; reject warning, critical, malformed or crash.
Run bounded historical E2E and `.venv/bin/pytest tests/python -q` after gates;
record all failures/timeouts and logs in health_run with affects_gate=false.
Timing is descriptive, never a performance gate. Keep safety budget timeouts.

## REQ-MMLUPRO-9960-PUBLISH
Exact experiment_id integer 9960, task_id exp9960-mmlupro-decision-audit,
milestone 2026.12.840. No model load/inference, generated_tokens=0,
verifier_is_oracle=false, target Qwen3.8-27B metadata pinned. Start execution
clock strictly at runner entry; append disjoint monotonic spans, no disk mtime.
Publish complete_positive, complete_null, or complete_disqualified honestly,
with all required scientific tables, checks, coverage and provenance. Progress
flushes at each phase and supervised subprocess heartbeats at most 60s apart.
Do not change prior milestones, research_conductor, or reconciliation documents.

## SCENARIO-MMLUPRO-9960-TAMPER
Changed seal, arm, question identity, prediction, label custody, source bytes,
artifact identity, gate log, or reduction must fail closed without evaluator IO.

## SCENARIO-MMLUPRO-9960-NULL
A zero primary lower bound fails the joint endpoint. Historical failures cannot
change a scientifically positive/null verdict or readiness. Empty acceptance
has undefined conditional risk, never an apparent zero-error certificate.
