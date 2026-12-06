# GSM-Plus Rust parity (Exp9885, V834)

## REQ-REPORT-9885-PARITY

Add an independent pure Rust float64 scorer with `forbid(unsafe_code)` for
all 14 sealed Exp9881 arms in Lane A and Pure-CAL150 Lane B. Authenticate
Exp9880 admission and Exp9881 head, feature and prediction references by
SHA-256. Score all 900 unique ordered GSM-Plus identities in TRAIN450,
CAL150 and TEST300 without opening label files, fitting heads or loading models.
Preserve linear, length-only, cubic KAN-TSL, whitened SVGP-KAN and transfers
from five source domains, including both PRMBench transfer heads.

### SCENARIO-REPORT-9885-PARITY

Compare independently computed Python and Rust probabilities against full and
TEST300 producer seals with absolute tolerance 1e-12. Require exact primary
and every selective decision at alphas 0.1, 0.2 and 0.4. Replay Lane A
SAFER/SCoRE/SCRC and Lane B Minimum-Support Pure-CAL150 TRAIN-only OOF-Quantile
FST-CP, family correction and 2610.35821 e-Closure. Null certificates and
the -1 safe endpoint accept nothing. Reject malformed/nonfinite parameters,
identity/order drift, policy drift and label paths, including symlinks.

## REQ-REPORT-9885-SCHEMA

Emit exactly one top-level `max_abs_prob_diff_all_heads` float; retain arm,
split and rule evidence under `parity_breakdown` and authenticated per-item
sidecars. Declare experiment_id=9885 (integer), task_id=
`exp9885-gsmplus-rust-parity`, milestone=`2026.12.834`, random_seed=9885,
no model load, zero generated tokens, zero label reads and zero unsafe blocks.
Retain pinned upstream GGUF provenance with inference_invoked=false.
Record batch timing and observed speedup descriptively, never as gates.

### SCENARIO-REPORT-9885-SCHEMA

Owned tests assert exact artifact identity before canonical publication.
Outside-checkout cold replay recomputes both languages, authenticates all
evidence, and rejects rehashed scientific or provenance drift. Include required
methodology, checks, receipts, budget, phase timings, checksum and health_run.

## REQ-REPORT-9885-GATES

Use `current_milestone_only_v1` for every artifact reporting readiness.
Readiness requires actual owned pytest including AST-discovered consumer tests,
100.0 percent owned Python statement coverage with zero exclusions, native
coverage, ruff, format, strict mypy, spec coverage, Rust fmt/clippy/test/release
build, zero unsafe tokens, cold replay, adversarial max_severity=0 and strict
verdict-row lint. Missing, failed and unrun owned checks fail readiness.
Preserve all historical code and conductor bytes. Legacy-only diagnostics
belong to repository health under the operator's current-milestone policy.

### SCENARIO-REPORT-9885-GATES

After current gates, run one bounded `.venv/bin/pytest tests/python -q`
repository health pass, recording ran, passed, failed, timeouts and wall_time_s
with affects_gate=false. Health and timing cannot affect readiness or verdict.
Stop measurement by 3300 seconds and publication by 4800 seconds.

## Verification

Owned tests: `tests/python/test_gsmplus_rust_parity_9885.py` and native unit
tests in `contrastive_energy_9885.rs`. The full 900-item CLI parity and
outside-checkout replay exercise applicable E2E-004 serialization behavior.
Ops/status/traceability reconciliation is owned by the conductor after exit.
