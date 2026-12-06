# V835 summarization pure-Rust numerical parity

REQ-REPORT-9898-AUTH: Authenticate pinned Exp9893 and Exp9894 artifacts and
feature, head, full-prediction and prediction-seal references. Score only the
900 admitted halueval/summarization identities in TRAIN450/CAL150/TEST300 order.
Never open evaluator labels, derive outcomes or load generator weights.

REQ-REPORT-9898-PARITY: A standalone Rust binary with forbid(unsafe_code)
reproduces float64 linear, length-only, cubic KAN-TSL and whitened SVGP-KAN
heads. Evaluate eight target heads and seven transfers from six sources in both
calibration lanes. Compare all 900 items, all 15 head families, both lanes and
all frozen decision rules against Exp9894, requiring probability error <=1e-12
and 100.0 percent decision agreement (FR-05, FR-08, NFR-01, NFR-02).

REQ-REPORT-9898-LANES: Replay inclusive SAFER/SCoRE/SCRC, primary-first FST-CP
(primary delta unchanged, secondary family rule only where sealed), e-Closure,
tertile CFC-PAC and summary-null rank CiteGuard p-values with one TEST300 BH
family per head. Preserve null thresholds and non-TEST BH null values. Do not
claim new statistical validity, held-out efficacy or sentence-level FDR.
Null ranks at floating-point ties must fall within the frozen-null rank bounds
induced by the 1e-12 head-score envelope. Report rank differences as diagnostics;
the head-probability tolerance and exact decision requirements stay unchanged.

REQ-REPORT-9898-GATES: Missing, duplicate, unrun or failed owned checks fail.
Owned pytest and every AST-discovered importing test must run. Require 100.0
percent statement coverage without exclusions, native coverage, ruff/format,
strict mypy, spec coverage, release build, cargo test, owned clippy, Rust format,
zero unsafe tokens, outside-checkout replay, adversarial severity zero and
strict verdict-row consistency before canonical publication. Unchanged-library
cargo diagnostics and the bounded full repository test run are health evidence
only; preserve exact cargo command receipts. gate_policy is
current_milestone_only_v1. No timing or observed speedup is a scientific gate.

REQ-REPORT-9898-ARTIFACT: Publish integer experiment_id 9898, exact task_id
exp9898-summ-rust-parity, milestone 2026.12.835, pinned upstream GGUF provenance
with inference_invoked=false, no model load, generated_tokens=0 and label access
zero. Emit one top-level max_abs_prob_diff_all_heads float; keep every per-head
and per-lane breakdown inside parity_breakdown. Hash item evidence and replay
scientific aggregates, provenance, readiness and sidecars to reject rehashing.
Retain descriptive Python/Rust batch times, disjoint measured monotonic spans,
durable task-local UTC start/end and a bounded post-gate health_run with
ran/passed/failed/timeouts/wall_time_s and affects_gate=false.

SCENARIO-REPORT-9898-BOUNDARIES: Synthetic policies exercise exact cuts, disabled
certificates, SCoRE ceil bins, CFC tertiles, conservative null ties and both BH
acceptance and rejection. Reject malformed shapes and nonfinite numbers.
SCENARIO-REPORT-9898-TAMPER: Reject changed sources, missing/reordered items or
heads, altered decisions, invalid identities, rehashed scientific aggregates,
sidecars and provenance. Preserve V834 scorer/wrapper/CLI and conductor bytes.
SCENARIO-REPORT-9898-HEALTH: Missing or failed gates disqualify independently of
historical failures and benchmark measurements. Run health once after gating.
