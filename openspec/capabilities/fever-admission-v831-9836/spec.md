# V831 FEVER admission (Exp9836)

- **REQ-REPORT-9836-AUTH:** Authenticate pinned Exp9835 retention, Exp9830
  public roster/seal/protocol, and Exp9831–9833 manifests and feature sidecars
  by SHA256. Follow only explicit public references; evaluator_labels.json
  remains unopened, including by hash readers and symlink aliases. Retained
  FEVER custody is checked independently of historical milestone gate scores.
- **SCENARIO-REPORT-9836-AUTH:** Reject changed hashes, substituted retention,
  seals, runtime, bindings, protocol, label access and malformed feature schema.
- **REQ-REPORT-9836-RAW:** Admit exactly900 unique sealed identities with
  TRAIN450/CAL150/TEST300 roles and finite float64 preregistered vectors.
  Cold-reduce every one of90 archived conditional/unconditional float32 NPY
  pairs in float64 across all feature families; require maximum absolute
  difference <=1e-12. Preserve answer-token positions and context signs.
- **SCENARIO-REPORT-9836-RAW:** Independent tiny logits verify reductions;
  reject missing/duplicate items, wrong roles/tokens, nonfinite values,
  raw hashes/dtypes and recomputation mismatches.
- **REQ-REPORT-9836-PUBLICATION:** Publish SHA256-bound full900, static and
  online feature-only sidecars. STREAM450 orders TRAIN450 by answer length
  then selection order in15 blocks of30; retain CAL150 and TEST300. Emit
  90 pair rows plus3 shard rows, no-model provenance, zero label access,
  monotonic phase measurements, runner identity and current-work receipts.
- **SCENARIO-REPORT-9836-PUBLICATION:** Outside-checkout replay reauthenticates
  and recomputes all evidence; reject rehashed aggregate/view/work tampering.
- **REQ-REPORT-9836-GATES:** current_milestone_only_v1 gates only new code and
  all existing AST-importing tests. Require executed pytest,100% statements
  without exclusions, ruff check/format, strict mypy, spec coverage, cold replay,
  verifier max_severity0 and strict row lint before canonical publication.
  Run the full Python suite once afterward with a safety timeout and retain
  failures/timeouts in health_run with affects_gate=false. Timing never gates
  quality. Stop measurement by3300s and remain within4800s overall.
- **SCENARIO-REPORT-9836-GATES:** Missing/failed checks disqualify; historical
  health failures and measured durations cannot change the current gate.
