# V835 Summarization decision audit — Exp9896

## REQ-REPORT-9896-SEALS
Authenticate pinned Exp9888, Exp9893, Exp9894 and Exp9895 artifact bytes and
all referenced public protocols, rosters, predictions, heads and checkpoints.
Exclude evaluator bytes from authentication. Require upstream TEST300 access
counts zero, exact document identity joins and no TEST labels in access audits.
Authentication must finish strictly before the single evaluator opening, using
monotonic nanosecond timestamps. An exclusive durable opening receipt precedes
IO; filesystem permission bits do not substitute for SHA256 authentication.
Do not change upstream files or require a particular upstream permission mode.
Retained authenticated TEST scalars support recovery and replay without
another evaluator read. Never infer outcomes from public selection indices.

## REQ-REPORT-9896-SCIENCE
Use all 300 independent documents and all 15 static/transfer and six online
arms. Freeze 10,000 shared replacement bootstrap draws, seed 9888, resampling
single-class draws, with linear .025/.975 quantiles. Positive AUROC difference
and control-minus-treatment Brier difference favor treatment. Report the same
draw checksum on every comparison. Freeze these score rules before label IO:
- Independent generalization requires both strict positive AUROC and Brier CI
  lower bounds against probability_length_rich, legacy_raw_energy, energy_donor
  and length_only, balanced 150/150 support, and nonempty primary/fair accepts
  with primary empirical accepted error no worse than the fair comparator.
- Prospective energy increment requires strict positive AUROC OR Brier CI lower
  bound against the fair probability_length_rich comparator.
- Shifted signal requires adaptive_localized_energy OR adaptive_kan_tsl_refit
  to beat both frozen_qa_prior and adaptive_probability_length_rich on the same
  endpoint (AUROC OR Brier), with strict positive CI lower bounds.
Auxiliary contrasts are descriptive, without multiplicity-adjusted discovery
claims. All static arms compare with the fair arm; all six transfer sources
compare with the target primary, fair arm and one another; all online arms
compare with frozen prior and matched control, excluding self comparisons.

## REQ-REPORT-9896-CERT
Apply sealed acceptance masks only; never fit or tune on TEST outcomes.
Report Primary-First Hierarchical Pure-CAL150 OOF-Quantile FST-CP with
primary delta=.05, alpha=.10, n_min=29. Its score requires sealed certification,
nonempty TEST accepts and empirical conditional accepted error <=.10. Secondary
arms/alphas remain diagnostic; no recycled primary delta. Retain CP bounds,
first-failure history, thresholds and TEST uncertainty. Report all Lane A
SAFER/SCoRE/SCRC adaptations, CFC-PAC (2603.27403) conditional length tertiles,
CiteGuard (2609.15830) summary-null conformal BH-FDR family at q=.05, and
e-Closure (2610.35821) marginal wrong-submission loss versus baseline CRC.
Do not conflate conditional accepted risk, FDR and marginal expected loss.
No unconditional target certificate or full paper reproduction is claimed;
fixed-stratum sampling does not establish exchangeability or iid errors.

## REQ-REPORT-9896-DIAGNOSTICS
Report the six-source transfer column into summarization: QA/dialogue/FEVER,
PRMBench/GSM-Plus, and general. Do not invent other target TEST results.
Report three sealed summary-length tertiles, CONCOR grounding margin
(mean conditional minus unconditional log probability of identical answer
tokens; negative margin as error ranking, no fitted orientation), descriptive
2606.29054 CRC feasibility, and all 300 per-unit static/pure/online outcomes.
GAP-ORACLE-DISTINCT: document-grounded summary faithfulness has no supplied
cheap executable oracle. No external judge, model load or inference is used;
verifier_is_oracle=false. This is a domain audit, not a proof that every possible
semantic oracle is impossible.

## REQ-REPORT-9896-GATES
Gate policy current_milestone_only_v1: require nonempty executed current-owned
checks and every existing test importing owned modules. Zero exclusions and
100.0 percent owned production statement coverage; ruff check and format check,
mypy --strict, spec coverage, AST importer inventory, outside-checkout cold
replay, adversarial verifier max_severity=0 and strict row consistency lint.
Run these before canonical publication. Run bounded historical E2E-018/021
and `.venv/bin/pytest tests/python -q` only after gates, recording every failure
and timeout in health_run with affects_gate=false. Health never changes scores.
Timing is measured, not a scientific gate. Safety deadlines: measurement 3300s,
verification reserve 1200s, publication reserve 300s, total hard cap 4800s.
Persist UTC task start/end plus disjoint monotonic phase spans and basis.
Artifact identity must be tested before publication: integer experiment_id=9896,
task_id=exp9896-summ-decision-audit, milestone=2026.12.835.
Complete positive only if independent generalization or shifted learning passes;
otherwise complete null. Failed owned gates produce complete disqualified.
Retain all required task schema fields, immutable science checksum, provenance,
receipts, command/log hashes and gate evidence. Cold replay verifies science,
identity and gate verdict from retained scalars, without evaluator reopening.

## Scenarios
- SCENARIO-REPORT-9896-SEALS: hash drift, duplicate identities, exposure and
  repeated opening fail closed; recovery and replay never reopen the vault.
- SCENARIO-REPORT-9896-SCIENCE: tied AUROC agrees with scalar reference;
  zero CI bounds, empty accepts and an online win over only one control fail.
- SCENARIO-REPORT-9896-CERT: empty FST accepts cannot pass; marginal/FDR wins
  cannot promote the conditional FST score; sealed mask drift fails.
- SCENARIO-REPORT-9896-GATES: missing/failed checks disqualify; unhealthy old
  tests cannot change a valid scientific verdict; identity drift fails replay.
