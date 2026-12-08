# V840 MMLU-Pro native production parity

FR-05 / FR-08 / NFR-01 / NFR-02. Deployment parity does not establish efficacy.

## REQ-MMLURUST-9962: Independent native scoring
Replay all 900 admitted items in sealed TRAIN360/CAL240/TEST300 order through
21 frozen heads, including both semantic residual heads, TOUCKAN (2610.29909)
and eleven zero-shot transfers. Rust must forbid unsafe code. Independently
recompute probabilities and raw scores from features and fitted parameters.
Maximum probability discrepancy against Python and the seal must be <=1e-12.
All deployment decisions must agree exactly. Timing is descriptive only.

## REQ-MMLURUST-9962-1: Calibration and annotation custody
Never open evaluator labels, fit a head, or refit a calibration policy. Replay
SCRC, SAFER, SCoRE, FST-CP at all three alphas, e-Closure, domain HG-CRC,
DS-CP, CSA frozen crossing cuts, CLIFT polarity bank, and multi-alpha nesting.
Recover DS numeric residuals from sealed TRAIN/CAL rank equations only.
Keep TEST predictions out of scorer operands. Authenticate every source hash,
identity, population, and prediction seal. Fail closed on drift.

## REQ-MMLURUST-9962-2: Artifact identity and readiness
Use exact integer experiment_id=9962, task_id=exp9962-mmlupro-rust-parity,
milestone=2026.12.840 and gate_policy=current_milestone_only_v1.
Publish a single top-level max_abs_prob_diff_all_heads and nested breakdown.
Missing, duplicate, unrun or failed owned checks disqualify. Require 100 percent
owned Python statements with zero exclusions and native line/function coverage.
Include all AST-discovered test importers. Unified verifier accepts loaded clean
or info-only reports and exit 0/1; warning, critical, crash and timeout fail.

## REQ-MMLURUST-9962-3: Honest execution provenance
Start the monotonic clock strictly at runner entry. Append closed disjoint spans
without rewriting previous spans or using disk mtime. Stop measurement by 3300s
and finish within 4800s. Flush phase and subprocess boundaries and long loops.
Post-gate bounded repository health records failures/timeouts without gate effect.
Authenticate retained code and results in outside-checkout cold replay.

## REQ-MMLURUST-9962-4: Reproducible qualification
Build release, run native tests and clippy, owned pytest, strict typing, formatting,
lint, spec coverage, cold replay, adversarial verification and strict verdict-row
lint before canonical publication. Preserve references and conductor bytes.

## SCENARIO-MMLURUST-9962-1: Full production replay
All 18,900 item/head pairs and every frozen policy lane agree; corrupt scores,
rank tables, identities, checksums, or decisions cannot qualify.

## SCENARIO-MMLURUST-9962-2: Verifier severity boundary
Clean (-1/exit 0/no flags) and info-only (0/exit 1/info flags) pass; warning (1),
critical (2), missing report, unloaded report, timeout and crash fail closed.

Implementation and validation receipts are recorded in the experiment artifact.
Ops and traceability reconciliation is owned by the conductor for this task.
