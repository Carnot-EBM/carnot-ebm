# V849 RAGTruth Data2txt shifted continuous learning

Status: specified before tests and implementation.
Gate policy: `current_milestone_only_v1`.

## Requirements

- REQ-V849-RAG-ONLINE-1: Authenticate Exp10083 public features and STREAM240. Keep all 240 TRAIN items disjoint from TEST180. Preserve V835 C0 and V844 C3 heads, transforms, and calibration.
- REQ-V849-RAG-ONLINE-2: Predict and atomically seal each of eight blocks before feedback. Each block has 30 items. Fit only released TRAIN240 labels. Compare frozen heads, spline refits, KAN-CL knot anchors, and matched online probability and length controls.
- REQ-V849-RAG-ONLINE-3: Run CFC-PAC, CAELUM, Severity-CTRC, SCRC-I, CSA, BB-CRC, BCEA, SLICE, e-GAI, CARE, and PACE as diagnostic shadows. Prove zero interference with a separate run. State proxy limits. Make no target risk certificate claim.
- REQ-V849-RAG-ONLINE-4: Execute real E2E-020 children with exits 0, 73, and 0. Crash after a pending prediction seal. Resume without early or repeated feedback. Require exact final checkpoint bytes and zero prediction difference.
- REQ-V849-RAG-ONLINE-5: Seal final heads and 180 TEST predictions per arm for Exp10086. Open no TEST annotation or evaluator vault. Cold replay must recompute predictions outside the checkout. Reject rehashed changes to predictions.
- REQ-V849-RAG-ONLINE-6: Gate only owned files and AST importers. Require full owned statement coverage, lint, format, strict types, spec coverage, cold replay, adversarial verification, and row lint. Record bounded repository health after gates. Report clocks and timings without timing assertions. Keep primary JSON below 10 MB. Bind identity and receipts with SHA256.

## Scenarios

- SCENARIO-V849-RAG-ONLINE-1: Source pins, role membership, feature layout, and source regime checks pass. Forbidden label roles fail before source decoding.
- SCENARIO-V849-RAG-ONLINE-2: Every seal has exactly 30 times its block index in released support. Initial residuals preserve each source prior. Knot importance changes only after release.
- SCENARIO-V849-RAG-ONLINE-3: Enabled and disabled shadows yield identical learner states and probabilities. Each shadow uses earlier support for its thresholds.
- SCENARIO-V849-RAG-ONLINE-4: Exit 73 leaves block four pending with 90 labels released. Resumed state equals the uninterrupted state byte for byte.
- SCENARIO-V849-RAG-ONLINE-5: Replay reads only public features, heads, and predictions. TEST labels remain unopened. Altered predictions fail replay even with updated sidecar hashes.
- SCENARIO-V849-RAG-ONLINE-6: Tests cover all verifier severity branches. Missing gates fail. Health failures and timeouts cannot change readiness. The artifact declares experiment 10085, task exp10085-ragtruth-data2txt-shifted-self-learning, milestone 2026.12.849, and integer seed 10085.
