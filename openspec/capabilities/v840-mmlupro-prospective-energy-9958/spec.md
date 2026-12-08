# V840 MMLU-Pro prospective energy (Exp9958)

## Requirements
- REQ-MMLUPRO-9958-AUTH: SHA256 authenticate Exp9952, Exp9957, Exp9940 and all ten retained head authorities. Align 900 unique question contexts and public roles. No generator invocation.
- REQ-MMLUPRO-9958-ISOLATION: Decode only individual TRAIN360 records, freeze all heads, five-fold OOF temperatures and candidate sequences, then decode only CAL240 records. Reject TEST300 and mixed-role requests before opening the vault. TEST300 label access count remains zero.
- REQ-MMLUPRO-9958-FIT: Fit ten TRAIN360 heads: localized primary, probability-length control, symmetric seven-value semantic residual pair, combined, cubic spline TSL, TOUCKAN, SVGP KAN, legacy and length. Transfer eleven heads unchanged from all ten retained authorities. TOUCKAN uses bounded univariate tanh branches, normalized sums and degree-three Chebyshev outer polynomials with learned inner scales and outer coefficients; binary classifier adaptation, no tractable moment claim.
- REQ-MMLUPRO-9958-CERT: CAL240 only: Lane A SAFER/SCoRE/SCRC; Lane B1 primary-first fixed-sequence CP at q_start=.15, n_min=29 for primary alpha=.10, diagnostic alphas .20/.40. Verify nested accepted sets across alpha on all 900 public feature rows. Lane B2 eight-domain simultaneous leaf/candidate CP (conservative HG-CRC adaptation, no parent fallback), DS-CP proximity diagnostics, CSA predictable bets and CLIFT polarity-aware signed lift bank. Lane B3 marginal bounded-loss e-closure. Preserve assumptions and distinguish numerical diagnostics from target certificates and paper reproductions.
- REQ-MMLUPRO-9958-SEAL: Seal portable fitted parameters, all 900x21 predictions and access audit with SHA256 before any TEST300 evaluation. Exact identity: integer experiment_id=9958, task_id=exp9958-mmlupro-prospective-energy, milestone=2026.12.840. Replay recomputes fits, calibrations and aggregates, rejects rehashed tampering.
- REQ-MMLUPRO-9958-GATES: current_milestone_only_v1 gates require all owned/importer tests, 100.0% statement coverage with zero exclusions, AST import inventory, ruff, format, strict mypy, spec coverage, outside-checkout replay, adversarial JSON verification and strict row lint. Clean and info-only verifier reports pass; warnings, criticals, missing reports, crashes and timeouts fail closed. Historical full-suite health runs after gates with a bound and never affect readiness.
- REQ-MMLUPRO-9958-CLOCK: Start execution clock at runner entry; append adjacent disjoint monotonic spans without filesystem timestamps. Flush every phase and heartbeat long calls. Stop measurement by 3300s; verification and publication within 4800s.

## Scenarios
- SCENARIO-MMLUPRO-9958-TAMPER: Changed pins, roles, dimensions, code, seals or rehashed aggregates are rejected.
- SCENARIO-MMLUPRO-9958-CLI: Direct CLI fits, seals, qualifies, checks, runs bounded health, then publishes a positive or disqualified artifact. Health failures do not affect gates.

## Verification
Owned pytest with zero-exclusion coverage; strict static checks; real direct CLI and outside-checkout cold replay serve the applicable artifact E2E path. No Rust, hardware or live model path changes.

## Implementation status
Implemented with tests written before implementation. The direct runner records owned coverage, static checks, cold replay, independent verification and bounded repository health in the canonical experiment artifact. Ops/status/traceability reconciliation is conductor-owned by operator instruction.
