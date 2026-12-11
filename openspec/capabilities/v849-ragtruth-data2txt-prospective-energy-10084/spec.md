# V849 RAGTruth Data2txt prospective energy

This capability fits small selectors on frozen logits. It seals predictions before
TEST180 evaluation. It does not load a generator or measure TEST efficacy.

## REQ-V849-RAG-STATIC-1
Authenticate Exp10083, the public role seal, and all 16 retained head authorities.
Decode source annotation records only after an exact TRAIN240 or CAL180 ID check.
Never decode TEST180 labels, spans, or severity tags. Keep the evaluator opaque.

### SCENARIO-V849-RAG-STATIC-1
Reject empty, mixed, duplicate, altered, or TEST annotation requests before reads.
Bind 600 independent sources to TRAIN240, CAL180, and TEST180 in sealed order.

## REQ-V849-RAG-STATIC-2
Fit ten item heads and three token heads on TRAIN240 only. Use five disjoint TRAIN
folds for item temperature choice. Preserve 17 transfer heads from 16 authorities
without any parameter change. Map source character spans through UTF-8 bytes.

### SCENARIO-V849-RAG-STATIC-2
Freeze all fitted parameters before CAL access. Confirm each transfer equals its
retained authority. Check fold separation and token span alignment.

## REQ-V849-RAG-STATIC-3
Calibrate on Pure-CAL180 only. Store FST-CP with n_min=29, SCRC-I, severity CTRC,
BB-CRC, RBWA-CRC, BCEA, Betting e-CRC, Kotte floors, and SLICE. Severity loss is
0 for faithful items, 1 for Subtle errors, and 2 for any Evident error. CTRC uses
upper-tail CVaR at 0.8 and a range-2 DKW envelope. Add feature-conditional CFC-PAC
thresholds with simultaneous CP bounds and a stability penalty. Add CAELUM proxy
abstention with TRAIN-selected uncertainty weight and CAL-only cut selection.
Store discrete CiteGuard, Smoothed-CT, and Betting e-BH token and span decisions.

### SCENARIO-V849-RAG-STATIC-3
Test exact tail integration, severity weights, conservative bounds, support
failure, three BCEA actions, seeded tie handling, and the three span-FDR lanes.
CFC-PAC is a categorical adaptation, not the continuous fixed-point theorem.
CAELUM uses two-context proxies, not semantic clusters or true matchability.
No exchangeability, unconditional FDR, or deployment certificate is claimed.

## REQ-V849-RAG-STATIC-4
Write hashed fitted-head, full-prediction, TEST180-prediction, and seal sidecars.
Keep primary JSON below 10 MB. Cold replay must refit from authenticated source
inputs and reject rehashed parameter, prediction, summary, and seal changes.

### SCENARIO-V849-RAG-STATIC-4
Replay through the real CLI from outside the checkout with PYTHONPATH unset.
Reject tampering even when the attacker updates JSON checksums and sidecar hashes.

## REQ-V849-RAG-STATIC-5
Gate only owned files and AST direct consumers. Require passing pytest, 100.0%
owned statements with no exclusions, ruff, format, strict mypy, spec coverage,
cold replay, loaded clean/info adversarial verification, and strict row lint.
Run the full Python suite once as post-gate health, with a total cap of 300 s.
Retain all failures and timeouts. Health and wall-clock duration have no gate vote.

### SCENARIO-V849-RAG-STATIC-5
Check all four verifier severity branches. Missing checks fail readiness. Record
health failures without changing readiness. Do not weaken shared or old code.

## REQ-V849-RAG-STATIC-6
Emit exact task identity, milestone 2026.12.849, experiment 10084, integer seed
10084, SHA256 checksum, current_milestone_only_v1, rows and per_unit_rows, measured
phase spans, runner identity, and timestamps. Set no_model_load, MODEL_SPECS=[],
generated_tokens=0, test_label_access_count=0, evaluator_vault_unopened=true, and
verifier_is_oracle=false. Flush timestamped progress at each phase and subprocess.

### SCENARIO-V849-RAG-STATIC-6
Validate the primary schema, checksum, size, all 27 item heads and three token
heads, clock continuity, and real runner entry. Leave ops reconciliation to the
conductor. Do not push or change the research conductor.
