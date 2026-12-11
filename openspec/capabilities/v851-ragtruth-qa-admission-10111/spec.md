# V851 RAGTruth QA admission

## Requirements

- REQ-V851-ADMIT-1: Authenticate Exp10104 and Exp10108 through Exp10110 with fixed SHA256 receipts. Admit exactly 600 unique public items.
- REQ-V851-ADMIT-2: Recompute all 60 retained raw pairs with float64 reducers. Require maximum absolute error at most 1e-12.
- REQ-V851-ADMIT-3: Derive static, online, and token features without labels. Include adjacent rank gaps, critical token proxies, and lexical retrieval coverage.
- REQ-V851-ADMIT-4: Publish hashed sidecars. Keep the primary artifact below 10 MB. Never open evaluator paths or symlink targets.
- REQ-V851-ADMIT-5: Gate only owned files and tests that directly import them. Require complete owned statement coverage and strict type checks.
- REQ-V851-ADMIT-6: Publish exact task identity, fixed seed, checksum, clocks, and provenance. Rebuild evidence during independent cold replay.

## Scenarios

- SCENARIO-V851-ADMIT-1: Valid public receipts admit TRAIN240, CAL180, and TEST180. Changed identities or hashes fail admission.
- SCENARIO-V851-ADMIT-2: Raw values reproduce stored scores and top-five log probabilities. Changed rank gaps fail admission.
- SCENARIO-V851-ADMIT-3: Lexical coverage uses public question, passages, and answer words. Critical token proxies use causal changes. No trained detector runs.
- SCENARIO-V851-ADMIT-4: Full token sidecars can exceed 10 MB. The primary remains below 10 MB. Private reads fail before hashing.
- SCENARIO-V851-ADMIT-5: The unified verifier accepts clean and info reports. It rejects warning, critical, missing, and tautology reports.
- SCENARIO-V851-ADMIT-6: Independent CLI replay rebuilds all views and numerical claims. Rehashed changes fail. Bounded health results never affect readiness.

## Scope

Rank gaps follow https://arxiv.org/abs/2612.12950 with five retained ranks.
Critical token proxies relate to https://arxiv.org/abs/2612.12952. They do not reproduce trained attributions.
Retrieval coverage relates to https://arxiv.org/abs/2610.22615. Lexical overlap does not establish factual support.
The gate policy is current_milestone_only_v1. Wall time is a measurement only.
The runner stops measurement by 3300 seconds. Health runs have a total 300 second limit.
The conductor updates ops documents and traceability after this task.
