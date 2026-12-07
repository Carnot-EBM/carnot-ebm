# V837 unconditional capstone (Exp9925)

REQ-REPORT-9925-AUTHORITY: Authenticate the frozen V837 input manifest, every present
Exp9913–Exp9924 outcome, and V789–V836 lineage by SHA-256. Preserve V836 design,
queue and Exp9912 receipts with rollover-safe preserved-path resolution. Never
modify or import historical_contract_inputs.py. Pin the manifest authority anchors.

REQ-REPORT-9925-OUTCOMES: Reconcile all thirteen slots unconditionally, including
Exp9925. Present rows require exact milestone 2026.12.837, exact task_id and exact
integer experiment_id. Record every identity mismatch; preserve missing, blocked,
null and disqualified evidence without rerunning producers or reporting partial.
Identity or tamper failures disqualify; failed/unrun current checks block readiness.

REQ-REPORT-9925-SCIENCE: Retain item-level GAP-ORACLE-DISTINCT, symmetric temporal
window token/span localization (arXiv:2608.18115; adaptation, not reproduction),
all category/subcategory/tool_type slices, Pure-CAL240 alpha=0.10 Primary-First
FST-CP, DS-CP, CiteGuard window-eBH and e-Closure. Keep sampling assumptions and
certification limits explicit. Preserve README-to-Tool-Output shifted KAN-CL,
native complete cost/setup-reuse A/B, pure Rust parity and offline Victris v38.

REQ-REPORT-9925-GATES: gate_policy=current_milestone_only_v1. Only owned code and
all AST-discovered importing tests gate readiness. Require executed owned tests,
100.0% statement coverage with zero exclusions, ruff, format, strict mypy, spec
coverage, outside-checkout replay, adversarial max_severity=0 and strict row lint.
Recompute stable G1–G4 with scripts/publication_gate.py --json. Their unmet external
conditions remain scientific publication boundaries, independent of owned gates.
Run the full Python suite once after owned gates, with a safety timeout, and record
all failures/timeouts in health_run with affects_gate=false. Timing never gates.

REQ-REPORT-9925-PROFILE: Record durable UTC and monotonic task start/end timestamps,
adjacent disjoint phase spans and measured content-validated manifest cache stats.
Offload large evidence to hashed sidecars; primary JSON must be strictly <10 MB.
Publish atomically only after validation. No model load, forward or generation.

REQ-REPORT-9925-CONTINUATION: Freeze V838 continuation decisions. Preserve scientific
nulls and blocked branches, forbid retrying them as wins, require preregistered
independent evidence, and distinguish offline fixtures from external arena matches.

SCENARIO-REPORT-9925-AUTHORITY: Rehashed identity edits, tampered receipts and shifted
roadmap filenames cannot silently change authenticated evidence.
SCENARIO-REPORT-9925-GATES: Missing checks and failed owned tests block; historical
health failures and wall-clock durations do not affect readiness or verdict.
SCENARIO-REPORT-9925-REPLAY: Cold replay reconstructs claims and verifies evidence,
validation logs, measured publication output and coverage data before publication.
