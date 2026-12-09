# V844 Wikipedia Rust parity (Exp10016)

## REQ-REPORT-10016-PARITY
Implement independent float64 pure Rust scoring with `#![forbid(unsafe_code)]`
for all 900 authenticated Exp10011 items, 23 Exp10012 item heads and three
token/span heads. Preserve TRAIN360/CAL240/TEST300 order and UTF-8 byte offsets.
Require item and token probability errors at most 1e-12, exact agreement of
all frozen decisions and zero unsafe blocks. Keep family errors nested inside
`parity_breakdown`. Report batch speedup only as a descriptive measurement.

### SCENARIO-REPORT-10016-PARITY
Replay the real release executable against independent Python results and
sealed item/token predictions. Reject changed shapes, nonfinite operands,
identity drift, rank drift and changed decisions. Exercise every head family.

## REQ-REPORT-10016-SMOOTHED
Reproduce Pure-CAL240 SCRC, SAFER, SCoRE, FST-CP, e-Closure, CiteGuard BH/BY,
HG-CRC, DS-CP, CSA and CLIFT. Reproduce smoothed conformal token/window
p-values `(greater + (equal + 1) * U_id)/(n_cal + 1)` with Exp10012 seed 10012,
SHA256 first 52 bits with midpoint scaling and stable hypothesis IDs. Compare
discrete and smoothed BH/BY discoveries at q=.10/.20. Respect whole tie blocks.
These are frozen diagnostics, without a target-domain statistical guarantee.

### SCENARIO-REPORT-10016-SMOOTHED
Check ties, score boundaries, ID order invariance, seed draws, both q values,
both correction methods and sealed token/window smoothed p-values.

## REQ-REPORT-10016-CUSTODY
Authenticate upstream artifacts, parameters, predictions and public features.
Read no evaluator labels or spans and no vault contents. Preserve all existing
shared Python modules, V842 references and conductor bytes. Cold replay from
outside the checkout must authenticate retained evidence and recompute parity.

### SCENARIO-REPORT-10016-CUSTODY
Reject hash drift, label-access seal drift, changed heads, offsets and
rehashed scientific or identity tampering.

## REQ-REPORT-10016-GATES
Readiness uses only executed current milestone checks and existing tests that
import owned modules. Require 100 percent owned Python statements with zero
exclusions, native coverage, AST importer inventory, lint, format, strict types,
spec references, Rust build/test/clippy and artifact QA. Clean and info-only
unified verifier receipts pass; warnings, critical flags and timeouts fail.
Record a bounded post-gate full Python health run with all failures/timeouts;
health never changes readiness. Timing measurements never gate.

### SCENARIO-REPORT-10016-SEVERITY
Accept clean max_severity=-1/exit0/empty flags and info-only max_severity=0/
exit1/info flags. Reject warning max_severity=1 and critical max_severity=2.

## REQ-REPORT-10016-PROVENANCE
Publish experiment_id=10016, task_id=exp10016-wiki-rust-parity,
milestone=2026.12.844, integer random_seed=10016, SHA256 checksum and
`gate_policy=current_milestone_only_v1`. Start the clock at runner entry;
retain adjacent append-only monotonic phase spans, UTC start/end, wall time,
clock reference and runner identity. Flush boundaries and child heartbeats.

### SCENARIO-REPORT-10016-REPLAY
Run the direct CLI, native replay and outside-checkout cold replay. Verify
exact typed identity, checksum and immutable closed phase spans before publish.
