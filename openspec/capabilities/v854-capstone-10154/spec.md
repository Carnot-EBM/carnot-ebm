# V854 unconditional capstone reconciliation

## REQ-V854-CAPSTONE-1
Authenticate all 12 slots with exact producer identities and pinned SHA256 bytes.
Require milestone 2026.12.854, exact task ID, experiment ID, and integer seed.
Keep missing identities visible. A blocker diagnostic supplies no producer identity.

### SCENARIO-V854-CAPSTONE-1
Reject changed bytes, wrong identities, boolean seeds, and missing producer fields.

## REQ-V854-CAPSTONE-2
Keep V789 through V853 sources read-only. Retain 65 lineage entries.
Pin V853 Exp10142 to sha256:518b86fd569447a552e8294801b8c4e4d1d05f7a7d7a309e8f15de792055b00f.

### SCENARIO-V854-CAPSTONE-2
Reject manifest drift and changed history. Never run historical producers.

## REQ-V854-CAPSTONE-3
Reconcile all outcomes after upstream passes, nulls, or blocks.
Emit blocked for external blocks. Never turn these blocks into partial results.
Keep measured claims separate from intended work.
Integrate Victris v55, MuSR TEST90, third-family C2 cost, and 31-head Rust parity.
Retain 21-benchmark synthesis scope with 5510 items and pre-sealed HaluEval summarization-Long authority.
Freeze V855 boundaries. Preserve nulls, missing cells, role seals, and unknown pretraining exposure.

### SCENARIO-V854-CAPSTONE-3
Emit positive when all producers authenticate and owned checks pass.
Keep missing or blocked measurements unavailable.

## REQ-V854-CAPSTONE-4
Use current_milestone_only_v1. Gate owned files and AST-discovered importing tests only.
Require 100.0 percent owned statement coverage with no exclusions.
Require strict types, formatting, spec references, cold replay, and strict row lint.
Use one verifier for clean, info, warn, and crit reports.
Accept info-only reports with flags and exit code 1. Reject warnings and critical findings.

### SCENARIO-V854-CAPSTONE-4
Fail unrun or failed owned checks. Health failures never change readiness.
Report timing only. Preserve the external Victris 1000 ms reply gate.

## REQ-V854-CAPSTONE-5
Recompute stable G1 through G4 with scripts/publication_gate.py --json.
Bind compact sidecars with SHA256. Keep primary JSON below 10000000 bytes.
Reject rehashed invented claims during cold replay.

### SCENARIO-V854-CAPSTONE-5
Replay outside the checkout. Reject checksum drift and changed sources.

## REQ-V854-CAPSTONE-6
Initialize phase timings at runner entry. Flush timestamped progress at each boundary.
Flush before and after each child call. Emit heartbeats within 60 seconds.
Stop measurement by 3300 seconds. Finish within 4800 seconds.
Run bounded post-gate health checks within 180 seconds. Retain all failures and timeouts.
Declare no model load, zero generated tokens, and verifier_is_oracle false.

### SCENARIO-V854-CAPSTONE-6
Publish all required identity, clock, gate, health, lineage, and summary fields.
Keep the result stable after final publication.
