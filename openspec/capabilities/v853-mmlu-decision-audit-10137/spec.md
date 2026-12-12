# V853 MMLU decision audit

Status: Implemented. Spec and tests preceded implementation.
Evidence: `results/experiment_10137_v853_mmlu_decision_audit.json`.

## Requirements

- REQ-V853-MMLU-AUD-1: Authenticate Exp10135 and Exp10136 seals before one TEST300 vault read. Retain labels for replay.
- REQ-V853-MMLU-AUD-2: Use 10000 paired question bootstrap draws with seed 10118. Apply Holm-Bonferroni across endpoint tests.
- REQ-V853-MMLU-AUD-3: Audit all frozen static policies. Report four macro disciplines and nineteen source transfers.
- REQ-V853-MMLU-AUD-4: Compare both learning priors against frozen and matched probability controls. Report proxy limits.
- REQ-V853-MMLU-AUD-5: Gate owned files and AST consumers. Require full statement coverage, strict types, and artifact checks.
- REQ-V853-MMLU-AUD-6: Publish exact identity, measured clocks, row evidence, and SHA256 sidecars. Keep primary JSON below 10000000 bytes.

## Scenarios

- SCENARIO-V853-MMLU-AUD-1: Reject changed seals or labels. Create an exclusive receipt before reading evaluator bytes.
- SCENARIO-V853-MMLU-AUD-2: Require positive AUROC and Brier gain intervals for the primary comparison. Secondary wins cannot rescue it.
- SCENARIO-V853-MMLU-AUD-3: Recompute frozen conformal actions. Report observed losses without target risk certificates.
- SCENARIO-V853-MMLU-AUD-4: Compare same-family C0 to C2 and cross-domain C2 to C2 learning on identical questions.
- SCENARIO-V853-MMLU-AUD-5: Accept clean and info-only verifier reports. Reject warnings, critical reports, and timeouts.
- SCENARIO-V853-MMLU-AUD-6: Replay retained labels outside the checkout. Reject changed sidecars, evidence, or verdicts.

## Method and limits

Use only frozen probabilities and CAL240 policies. Do not fit after opening TEST300.
Set the artifact seed to 10137. Set the bootstrap seed to 10118.
Compare localized_contrastive_energy against probability_length_rich as the sole primary test.
Require both positive 95 percent gain intervals and Holm rejection for a positive verdict.
Report combined_rich fusion, symmetric CGM, HalluField, and Fes as secondary comparisons.
Use STEM, Humanities, Social Sciences, and Other as sealed macro disciplines.
Report FST-CP, SCRC-I, CTRC, BB-CRC, RBWA-CRC, BCEA, eCRC, Kotte, and SLICE diagnostics.
Report CompCRC, SCOPE, SCORE, CFC-PAC, CAELUM, GeoCA, TECP, and CPR diagnostics.
HalluField uses one frozen token path. It does not sample new likelihood paths.
Fes uses vocabulary free energy. It does not use attention Laplacian spectra.
GeoCA uses logit geometry. TECP uses vocabulary entropy. CPR uses discipline groups without graph search.
Retain citations: https://arxiv.org/abs/2509.10753 and https://arxiv.org/abs/2606.19404.
Retain citations: https://arxiv.org/abs/2604.27914 and https://arxiv.org/abs/2509.00461.
Retain citation: https://arxiv.org/abs/2605.08077.
Keep all target certificate claims false. Balanced selection does not establish deployment exchangeability.
Set gate_policy to current_milestone_only_v1. Run repository health after gates for at most 300 seconds.
Report every health failure and timeout. Health results cannot change gates, readiness, or efficacy.
Report time as measurement. Stop measurement by 3300 seconds. Finish within 4800 seconds.
Print flushed timestamped phase lines. Keep heartbeat gaps below 60 seconds.
Write source files in chunks of at most 200 lines.
Leave ops and traceability reconciliation to the conductor.
