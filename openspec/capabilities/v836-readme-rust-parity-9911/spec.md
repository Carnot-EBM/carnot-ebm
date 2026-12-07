# V836 README pure Rust parity (Exp9911)

Status: implemented; qualification receipts are published with the Exp9911 artifact.

## REQ-REPORT-9911-PARITY (FR-05, FR-08)
Replay every one of the 900 admitted lettucedetect-readme identities in producer
order (TRAIN360/CAL240/TEST300), all 16 frozen item heads including seven source
domains, and all three answer-token localization heads. Compare independently
computed Python and Rust float64 probabilities and token/window scores with the
Exp9907 seal, using absolute tolerance 1e-12. All deployed decisions agree exactly.
Replay all frozen CAL240 SCRC, SAFER, SCoRE, primary-first FST-CP, CFC-PAC,
CiteGuard BH/BY and e-Closure rules, plus token/window BH/BY. Frozen rank tables
are reconstructed from CAL240 numerical scores/ranks only when upstream omitted
null scores. Rank changes at floating point ties are bounded and reported inside
parity_breakdown; scores and exact decisions remain gates. Pooled token ranks
remain diagnostics. No predictive efficacy or target certificate is claimed.

## REQ-REPORT-9911-CUSTODY (NFR-01, NFR-02)
Authenticate upstream artifacts, prediction seals and operands by SHA256. Never
open the evaluator vault or TEST300 labels/spans. Do not fit heads or load a
model. Preserve all existing files, V835 reference code, manifests and conductor.
The new Rust binary forbids unsafe code and contains zero unsafe tokens.

## REQ-REPORT-9911-GATES
Use current_milestone_only_v1. Owned tests and AST-discovered importing tests,
100 percent owned statement coverage with zero exclusions, Rust coverage,
build/test/clippy/fmt, ruff, strict mypy, spec coverage, outside-checkout replay,
adversarial verifier (maximum severity zero), and strict verdict-row lint must
run and pass before canonical publication. Repository-wide pytest is a bounded
post-gate health run, affects_gate=false, with all failures/timeouts retained.
Timing and speedup are descriptive measurements and never gate readiness.
Record task-local UTC and monotonic timestamps and disjoint phase spans.

## REQ-REPORT-9911-ARTIFACT
Publish results/experiment_9911_v836_readme_rust_parity.json with experiment_id
integer 9911, task_id exp9911-readme-rust-parity, milestone 2026.12.836, pinned
GGUF provenance (inference_invoked=false), zero generated tokens/label accesses,
all required receipts, and authenticated per-item evidence. Emit exactly one
top-level max_abs_prob_diff_all_heads and one max_abs_token_score_diff; every
head/lane difference lives inside parity_breakdown. Use positive or disqualified
verdicts derived solely from complete owned gates. Rehashed semantic tampering
must fail cold replay. Publication follows checks of a concrete candidate.

## SCENARIO-REPORT-9911-BOUNDARIES
Exercise inclusive thresholds, null certificates, cubic endpoints, GP scoring,
finite/shape validation, conservative rank ties, BH/BY, final short windows,
Unicode byte offsets, missing gates and failed checks. A pre-publication owned
test asserts the exact milestone, task ID and integer experiment ID.
