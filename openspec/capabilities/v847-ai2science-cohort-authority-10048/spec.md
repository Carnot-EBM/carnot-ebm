# V847 ARC-Challenge cohort authority

## Requirements

- REQ-V847-AI2SCI-1: Authenticate all three official ARC-Challenge parquets before parsing. Pin the test hash to 62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9. Pin validation to 395a5c88d1580d69855fbaee9450270578df1ad5af6259771cd0a42c20e99f05. The requested train hash is e488c1587ffdcfc8443f55c653488a95cd471c5790e0746c6bfe4cecf20962cb. Require operator approval before correcting this hash. Authenticate the frozen Qwen3.8-27B Q4_K_M vocabulary. Use vocab_only=True and n_gpu_layers=0. Use add_bos=False and special=False. Require both answer variants to fit 512 tokens. Select the wrong choice with the closest answer token count. Break ties by answer text and choice label. Perform no inference.
- REQ-V847-AI2SCI-2: Normalize question identities. Keep official test, validation, then train priority when duplicate questions occur. Admit each question once across all splits. Index candidate question and answer shingles with twelve normalized words. Scan every retained V823-V846 public roster from Exp9738 through Exp10034. Require every prior authority and at least 51 rosters. Exclude all questions with prior shingle hits. Never decode prior evaluator vaults. Report unknown pretraining exposure as unknown.
- REQ-V847-AI2SCI-3: Require eligible test counts from 1000 through 1172. Require validation counts from 250 through 299. Require train counts from 1000 through 1119. Do not require exact observed counts. Rank questions with SHA256 and seed10048. Select TRAIN360 from official train, CAL240 from official validation, and TEST300 from official test. Assign half of each split to each answer class. Use one question per item. Seal 900 public items and two equal shards: a=[0,450], b=[450,900].
- REQ-V847-AI2SCI-4: Seal public roles and protocol before creating private evaluator files. Hide source answer keys, alternatives, and class labels. Create a read-only TEST300 vault with exclusive creation. Keep the retained vault unopened. Replay may hash its opaque bytes. Rebuild expected private bytes from authenticated sources. Report measured split purity, length AUROCs, token bounds, overlap counts, and per-unit metrics.
- REQ-V847-AI2SCI-5: Bind artifacts to experiment10048, task exp10048-ai2science-cohort-authority, milestone2026.12.847, and integer seed10048. Use semantic SHA256 checksums and gate_policy=current_milestone_only_v1. Gate owned code and AST-discovered importing tests only. Require 100.0% owned statement coverage with zero exclusions. Require strict typing, direct defining-module imports, lint, format, spec coverage, cold replay, verifier, and row lint. Accept clean severity -1 and info-only severity0 reports. Reject warnings, criticals, malformed reports, and timeouts. Report clocks, runner identity, and phase spans from runner entry. Flush phase boundaries and loop heartbeats within 60 seconds. Stop measurement by3300s, verification by4500s, and publication by4800s. Timing is measured only. Run historical E2E and repository tests after gates within 180 seconds. Record every observed failure and timeout. Health results never affect readiness. The conductor updates ops and traceability files.

## Scenarios

- SCENARIO-V847-AI2SCI-1: Wrong source or vocabulary hashes fail before parsing. Invalid choices and missing answer keys fail eligibility. Token overflow and answer boundary changes fail eligibility. Deterministic ties select the same wrong choice.
- SCENARIO-V847-AI2SCI-2: Repeated questions cannot cross roles. Prior question or answer shingles exclude their questions. Numeric token arrays and private files add no exposure. Missing roster authorities fail closed.
- SCENARIO-V847-AI2SCI-3: Range endpoints pass when pools are feasible. Counts outside each range fail. Reversed input preserves selection, balance, official split purity, and shard boundaries.
- SCENARIO-V847-AI2SCI-4: Public label leaks, changed shards, forged summaries, and altered vault bytes fail replay. Writable vaults fail replay. Cold replay runs outside the checkout without decoding the retained vault.
- SCENARIO-V847-AI2SCI-5: Tests assert exact identities, checksums, four verifier severities, direct imports, and coverage accounting. Failed or missing gates disqualify readiness. Historical failures cannot change readiness. All new production statements execute in owned tests.

## Verification status

The owned tests pass 13 cases.
They cover all 386 new production statements, with zero exclusions.
Strict typing, lint, formatting, and spec references pass.
The runner publishes input hash mismatches as blocked results.
It creates no roster or vault when source authentication fails.
The conductor owns ops and traceability reconciliation.
