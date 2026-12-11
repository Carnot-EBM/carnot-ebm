# V849 RAGTruth Data2txt decision audit (Exp10086)

Status: implemented. Scope: sealed CPU reductions. No model inference or TEST fitting.

## REQ-V849-RAG-AUDIT-1 — Seal custody
Authenticate Exp10076, Exp10083, Exp10084 and Exp10085 and their referenced public
seals before any evaluator byte is read or hashed. Check identities, hashes,
role order, prediction support, fitted heads and label access records. Persist
an exclusive opening receipt. Record monotonic authentication and opening times.
Open TEST180 once and retain labels and spans for replay. Never reopen the vault.

SCENARIO-V849-RAG-AUDIT-1: A valid seal permits one opening. Altered public
seals, missing arms, duplicate IDs and a second opening fail closed. Tests use
synthetic annotations and never open the real evaluator.

## REQ-V849-RAG-AUDIT-2 — Primary decision
Use 10000 paired source-document bootstrap draws with seed 10076. Artifact seed
is integer 10086. GAP-ORACLE-DISTINCT compares localized_contrastive_energy with
probability_length_rich. Positive requires both AUROC gain and Brier reduction
95 percent lower limits strictly above zero. Secondary tests cannot rescue it.
Use Holm-Bonferroni across secondary endpoint tests, including fusion, symmetric
CGM, transfer, online and reported strata. Keep unsupported strata unmeasured.

SCENARIO-V849-RAG-AUDIT-2: Independently checked tied ranks, paired Brier draws,
null intervals and a Holm family preserve the primary rule.

## REQ-V849-RAG-AUDIT-3 — Risk and severity
Audit frozen Pure-CAL180 FST-CP, SCRC-I, severity-weighted CTRC, BB-CRC,
RBWA-CRC, Betting e-CRC, Kotte floor, SLICE, BCEA, CFC-PAC and CAELUM policies.
Retain their distinct risk scopes. Use source severity tags: Evident weight 2,
Subtle-only weight 1, faithful weight 0. Include faithful controls in each
severity detection stratum. These are sealed diagnostic adaptations, not new
target certificates or full paper reproductions. BCEA acquires no new evidence.

SCENARIO-V849-RAG-AUDIT-3: Recompute acceptance masks and BCEA actions; reject
action drift. Tail loss uses severity weights and zero loss on abstention.

## REQ-V849-RAG-AUDIT-4 — Localization and shift
Audit three token/span arms with source documents as bootstrap units. Verify
sealed p-values, seeded smoothing, e-values and fixed eight-token windows.
Compare Betting e-BH, Smoothed-CT and CiteGuard at q=0.1 and 0.2, with BH/BY
controls and paired FDP/recall intervals. Report official-test versus disjoint
train, source model and TRAIN240 length tertiles. Report all 16 transfer sources
and C0 versus C3 prior groups on target Zero-Shift C2. Report ten online arms
from summ and wiki priors. Domain and runtime shifts are confounded.

SCENARIO-V849-RAG-AUDIT-4: Row metrics reduce to headlines; controller decisions
match seals. Strata and online contrasts retain their sample support.

## REQ-V849-RAG-AUDIT-5 — Current-code gates
Use current_milestone_only_v1. Gate owned files and AST-discovered importers.
Run owned pytest, 100.0 percent owned statement coverage with zero exclusions,
ruff, format, mypy --strict, spec coverage, outside-checkout cold replay,
adversarial_verify --json and strict verdict row lint. Test clean, info, warning
and critical verifier reports. Missing checks fail completion. Run repository
pytest after gates with a limit at most 300 seconds; retain every reported
failure and timeout as health only. Timing is reported, never a pass condition.

SCENARIO-V849-RAG-AUDIT-5: Failed gates disqualify; historical health failures
have no effect on scores or verdicts. Measure coverage from real owned tests.

## REQ-V849-RAG-AUDIT-6 — Compact reproducible publication
Publish results/experiment_10086_v849_ragtruth_data2txt_decision_audit.json with
all required task fields, 180 compact rows and equal per_unit_rows. Enforce a
strict primary size below 10000000 bytes. Store detailed per-arm conformal,
span and bootstrap tables in SHA256-bound sidecars. Replay recomputes science,
authenticates sidecars and code, and rejects changed reductions or verdicts.
Flush timestamped phase lines, including before/after bootstrap, span and child
calls. Keep runner-entry clocks and phase spans. Load no model; generated_tokens
is 0, MODEL_SPECS is [], and verifier_is_oracle is false.

SCENARIO-V849-RAG-AUDIT-6: A real child replays outside the checkout without
PYTHONPATH or evaluator reads. Tampered sidecars, science and size fail closed.
