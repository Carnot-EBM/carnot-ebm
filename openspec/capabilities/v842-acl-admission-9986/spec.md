# V842 ACL admission (Exp9986)

## Requirements

- **REQ-REPORT-9986-CUSTODY**: Authenticate pinned Exp9980 and Exp9983–9985
  SHA256 receipts and their public sidecars. Admit exactly 840 disjoint items
  in selection order, L_pad=1024, roles TRAIN300/CAL240/TEST300. Never open or
  hash evaluator labels or spans. Record zero admission label accesses.
- **REQ-REPORT-9986-RECOMPUTE**: Independently reduce every one of the 84
  float32 dual-pass T+1 NPY pairs in float64. Compare all retained baseline
  features, semantic diagnostics, top-k ingredients and candidate margins
  within 1e-12. Reject hash, identity, shape, finite-value and numerical drift.
- **REQ-REPORT-9986-TRACES**: Verify all 840 token identities and continuous
  half-open UTF-8 answer byte partitions, allowing a token to split a multibyte
  character. Verify retained potentials and same-pass post-answer spill.
- **REQ-REPORT-9986-FEATURES**: Publish finite matched energy and probability
  matrices using identical pooling. Include CGM candidate grounding terms
  (answer-logit gain versus log-probability gain), Semantic Energy vocabulary
  free energy/top-two margins, Spilled Energy, uniform causal CORTEX scalar
  residuals, and population free-energy dispersion. Pairwise CGM uses a shared
  rival from the intersection of retained top-five identities, excludes the
  answer, and records unavailable positions rather than inventing logits.
  Derive cumulative prefix sums/means/drift and top-five identity overlap,
  margin stability and probability controls from both retained trace schemas.
- **REQ-REPORT-9986-VIEWS**: Hash full, static, STREAM300 and per-token views.
  Ten stream blocks contain thirty unique TRAIN300 items each, ten per public
  answer-length rank tertile. This label-free balancing is not a claim of
  per-block class balance. Preserve sealed roles and all 300 training items.
- **REQ-REPORT-9986-GATES**: current_milestone_only_v1 gates require owned
  pytest, 100.0% statement coverage with zero exclusions, AST-discovered
  importing tests, ruff, format, strict mypy with direct helper imports, spec
  coverage, outside-checkout cold replay, adversarial verification and row lint.
  Unified verifier accepts clean (-1) and info (0), rejects warning (1) and
  critical (2), timeouts, unloaded reports, nonzero severe counts and bad exits.
  Run the full Python health suite once after gates, bounded to 600 seconds;
  retain every failure/timeout without changing readiness. No elapsed-time gates.
- **REQ-REPORT-9986-PUBLICATION**: Bind every owned data artifact to experiment
  9986, task exp9986-acl-admission, milestone 2026.12.842 and explicit pinned
  target_model provenance. No weights load, generation, training or efficacy
  measurement. Publish task timestamps, runner-entry monotonic clock reference
  and append-only disjoint subphase spans. Stop measurement before 3300 seconds.
  Emit flushed boundaries, check receipts and periodic loop/child heartbeats.
  Cold replay rederives claims and hashed views and rejects rehashed tampering.

## Scientific scope

These are frozen-logit diagnostic adaptations. Semantic Energy
(https://arxiv.org/abs/2508.14496) originally includes semantic clustering;
no clustering or hidden activations are available here. Spilled Energy
(https://arxiv.org/abs/2602.18671) uses E_token[t]-M[t+1]. CORTEX uses a uniform
preceding-token mean here because attention is absent. Dispersion inspired by
https://arxiv.org/abs/2606.19404 uses vocabulary free energy, not attention
Laplacians or the original Fes detector. CONCOR
(https://arxiv.org/abs/2611.30460) motivates candidate margin contrasts; rivals
here are public model alternatives, not gold hallucinated competitors.
SHARS (https://arxiv.org/abs/2606.03628) motivates prefix accumulation diagnostics;
no rejection sampling, long-CoT generation or hallucination detector is run.
GURI (https://arxiv.org/abs/2610.19996) motivates identity-aware margin diagnostics;
no trained GURI representation or detection score is claimed.

## Scenarios

- **SCENARIO-REPORT-9986-CUSTODY**: Tiny real NPY archives exercise all three
  collector schemas, raw tampering, duplicate coverage and byte-offset drift.
- **SCENARIO-REPORT-9986-GATES**: All four severity branches, missing checks,
  failed health isolation, strict direct imports and actual CLI entrypoint run.
- **SCENARIO-REPORT-9986-REPLAY**: Private publication cold-replays; changing a
  summary or view and recomputing its checksum still fails numerical replay.

Status: specified before implementation; verification recorded in the artifact.
