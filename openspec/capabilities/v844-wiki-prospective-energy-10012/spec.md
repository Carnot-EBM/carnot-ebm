# V844 Wikipedia prospective energy (Exp10012)

## REQ-REPORT-10012-AUTH
Authenticate pinned Exp10011 admission, Exp9994 cohort and Exp10006 contract.
Authenticate all twelve retained authorities and head sidecars: ACL 9987,
MMLU-Pro 9958, NLI-FEVER 9933, Tool 9920, README 9907, Summ 9894,
GSM-Plus 9881, PRMBench 9868, FEVER 9838, QA 9825, Dialogue 9812, General 9799.
Require 900 distinct contexts in sealed TRAIN360/CAL240/official TEST300 order.

### SCENARIO-REPORT-10012-TAMPER
Changed hashes, identities, role seals and prediction payloads fail closed,
including attacker-rehashed aggregate changes during independent replay.

## REQ-REPORT-10012-ISOLATION
Decode only requested TRAIN360 or CAL240 Arrow rows after selection. Never open
or hash the official test parquet or evaluator vault. Reject mixed-role requests
before file access. Count TEST300 label and span access separately, both zero.

### SCENARIO-REPORT-10012-ISOLATION
Instrument Arrow projection and private file access. Assert no TEST identities
reach any annotation decoder; UTF-8 character spans align through byte offsets.

## REQ-REPORT-10012-FIT
Fit ten item heads on TRAIN360: localized_contrastive_energy,
probability_length_rich, symmetric cgm_semantic_energy and cgm_prob_control,
touckan_energy (2610.29909), kan_tsl_energy, svgp_kan_energy, combined_rich,
legacy_raw_energy, length_only. Use five context-disjoint stratified OOF folds
for temperature selection. Freeze all transforms, temperatures and ordered
q=.15:.05:.90 candidate cuts before CAL240 access. Transfer twelve retained
localized heads plus ACL touckan unchanged, with no refitting.
Fit token_contrastive_energy, token_prob_entropy and
 token_yamada_arase_predictability using TRAIN360 character spans only.
Yamada/Arase 2608.15804 is a causal predictability adaptation, not masked-encoder
training or learned semantic evidence alignment. Keep generator weights frozen.

### SCENARIO-REPORT-10012-FIT
Real operands exercise all 23 item heads and three supervised token heads.
Check complete disjoint OOF coverage, source parameter equality and fit roles.

## REQ-REPORT-10012-CAL
Use Pure-CAL240 Primary-First FST-CP q_start=.15, n_min=29 at alpha=.10,
with alpha=.20/.40 diagnostics and multi-alpha acceptance monotonicity. Also
calibrate HG-CRC, DS-CP, CSA, CLIFT and e-Closure without TEST annotations.
Use faithful CAL context maxima for discrete CiteGuard token/span p-values.
Compare BH and BY at q=.10/.20 against deterministic seeded tie-block Smoothed
Conformal Testing (2611.27315), p=(greater+(equal+1)*U)/(n+1). Bind independent
auxiliary draws to stable hypothesis IDs, never sort them by score. Preserve
ties. Freeze eight-token windows; report exchangeability/dependence assumptions
as unestablished and no TEST efficacy or FDR guarantee. A fixed seed supports
replay, not a conditional validity claim for a deterministic randomization.

### SCENARIO-REPORT-10012-CAL
Test tied/no-tie/above-null scores, deterministic order invariance, unique IDs,
invalid inputs, BH/BY comparisons, exact discrete floors and monotone FST cuts.

## REQ-REPORT-10012-SEAL
Seal fitted_heads.json and predictions.json with SHA256 receipts before any
TEST access. Include all 900 item and token predictions and access audit.
Publish exact experiment_id integer 10012, task_id exp10012-wiki-prospective-energy,
milestone 2026.12.844, integer seed 10012 and canonical SHA256 checksum.
Declare MODEL_SPECS=[], no_model_load and verifier_is_oracle=false.
Initialize clock strictly at runner entry; append disjoint launch, input_load,
compute, owned_gates, cold_replay, artifact_gates, health_run and publication
spans. Include UTC endpoints, wall time, runner identity and clock reference.
Flush every phase and heartbeat native/subprocess waits. Stop measurement at
3300 seconds and use process safety timeouts within the 4800-second cap.

### SCENARIO-REPORT-10012-SEAL
Check exact typed identity, checksums, all sidecar bindings, append-only clock
spans and outside-checkout numerical refit. Reject rehashed claim drift.

## REQ-REPORT-10012-GATES
Readiness uses current_milestone_only_v1 and requires owned pytest plus every
AST importing test, 100.0% owned statement coverage with zero exclusions, ruff,
format, strict mypy with direct helper imports, spec coverage, outside-checkout
cold replay, unified adversarial_verify --json and strict verdict row lint.
Missing/unrun checks fail. Accept clean (-1, exit 0, []) and info-only (0, exit 1)
verifier reports; reject warnings, criticals, invalid exits and timeouts.
Run bounded repository Python health and E2E-018/021 after gates, recording
ran/passed/failed/timeouts/wall_time_s with affects_gate=false. Health results
and wall-clock measurements never change readiness. Reconciliation of ops and
traceability is delegated to the conductor by the task's final instruction.

### SCENARIO-REPORT-10012-CLI
Run the real CPU CLI and numerical cold replay. Owned tests exercise success,
failure, health isolation, verifier severity handling and gate-before-publication.

Status: specified before tests and implementation; qualification recorded in result.
