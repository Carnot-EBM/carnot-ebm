# V838 unconditional capstone (Exp9938)

REQ-REPORT-9938-AUTHORITY: Authenticate the frozen V838 input manifest, preserved
V837 design/queue, Exp9925 and V789–V837 lineage with unchanged SHA256 pins.
Permit relocation only under the same digest. Never import or modify historical
contract inputs or execute upstream experiment code. Historical evidence is read-only.

REQ-REPORT-9938-OUTCOMES: Reconcile all thirteen Exp9926–Exp9938 slots even when
upstream outcomes are null, missing, blocked or disqualified. Require exact string
milestone 2026.12.838, task_id, integer experiment_id (no bool/float) and gate_policy
current_milestone_only_v1. Report identity_issues and every producer adversarial,
provenance and corrigendum flag. Never upgrade honest nulls or infer science wins.

REQ-REPORT-9938-SCIENCE: Retain NLI-FEVER extrinsic grounding and all nine source
regimes (ten heads), V835 Summ versus V831 FEVER contrasts, Pure-CAL240 alpha=0.10
Primary-First FST-CP and distinct DS-CP/HGCRC/CSA/e-Closure limits. Retain TAUTOLOGY-
clean shifted self-learning, KAN-CL and exit73 recovery, native service/adaptation
costs and shared-prep A/B, zero-unsafe pure-Rust parity and offline Victris v39.
Keep producer scores, nulls, disqualification and sampling limitations visible.
Bulky tables and complete producer evidence live in hashed sidecars.

REQ-REPORT-9938-GATES: Only executed checks of owned V838 code and every existing
AST-discovered importing test gate readiness. Require 100.0 percent statements
with zero exclusions, ruff check, ruff format --check, strict mypy, spec coverage,
outside-checkout cold replay, adversarial verifier_check max_severity=0 and strict
row consistency before canonical publication. Failed or absent checks disqualify.
Recompute stable G1–G4 using scripts/publication_gate.py --json; unmet external
publication conditions never become a deprecated publication_blocker_count.
Older suites run once after gates with bounded process safety timeouts; health_run
records ran, passed, failed, timeouts and wall_time_s with affects_gate=false.
Health results and wall-clock measurements never change readiness or verdicts.

REQ-REPORT-9938-PROFILE: Initialize the execution clock strictly at runner entry.
Record append-only adjacent disjoint monotonic phase spans and actual cached
manifest cold parsing/warm lookup profiles. Never backdate from disk mtime.
Flush progress before/after phases and subprocesses and at least every 60 seconds.
Primary JSON must be strictly below 10000000 bytes, published atomically after
checks. No model load or generation. Stop measurement within 3300 seconds and
bound verification/publication to the 4800 second process safety budget.

REQ-REPORT-9938-CONTINUATION: Freeze V839 continuation_decisions retaining honest
nulls, flagged and disqualified evidence. Require preregistered independent tests
for science, qualified native cost reruns and external heldout matches within
Victris's external 1000 ms budget. Never retry a null as a win.

SCENARIO-REPORT-9938-AUTHORITY: Reject pinned-byte, manifest and exact-identity
mutations; relocated unchanged evidence remains valid.
SCENARIO-REPORT-9938-GATES: Failed, missing and unrun current checks fail closed;
historical health failures and descriptive timing cannot affect gates.
SCENARIO-REPORT-9938-REPLAY: Cold replay authenticates input and sidecar bytes,
validation logs, coverage data and publication output; a recomputed checksum
cannot legitimize invented claims or altered rows.
