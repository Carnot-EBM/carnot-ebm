# V849 Victris generation 50

## Requirements

### REQ-V849-VICTRIS-1: Pin dispatch before replay

Use a fixed CPU dispatch manifest: binary tree width 16, float64, chunk size 3,
and stable candidate order. Check both dispatch and score bits before accepting
replay trajectories. Reject changed pins and changed bits before state updates.
This adapts Detent's dispatch-pin idea. It does not implement GPU serving kernels.

### REQ-V849-VICTRIS-2: Weight severe errors

Compute bounded severity as implausibility times impact. Reject nonfinite values
and values outside [0, 1]. Track at most 512 released losses. Use the mean plus
a Hoeffding correction to reject high severity. Missing labels do not train.
Severity is a tactical risk proxy. It is not an LLM factuality judgement.

### REQ-V849-VICTRIS-3: Condition quantiles on fixed features

Use four fixed feature cells and at most 512 calibration residuals per cell.
Residuals are released severity minus predicted risk. Shrink alpha=0.2 by
sqrt(log(2*4/0.05)/(2*n)). Use rank ceil((n+1)*(1-shrunk_alpha)).
If the rank exceeds n, abstain. Otherwise accept predicted risk at or below
0.35 minus the residual quantile. This is a finite-cell CFC-PAC adaptation.
The bound needs IID calibration within fixed cells and a frozen score map.
No continuous quantile regression or guarantee under arbitrary drift is claimed.

### REQ-V849-VICTRIS-4: Separate uncertainty and matchability

Use at most 16 categorical clarification distributions over at most 16 clusters.
Compute aleatoric risk as mean entropy and epistemic risk as entropy of the mean
minus mean entropy. Normalize by log(cluster count). Reject invalid distributions.
Abstain if predicted matchability is below 0.6 or epistemic risk exceeds 0.2.
Clarify if aleatoric risk exceeds 0.5. Otherwise act. Matchability is a feature
proxy, not an oracle label. This finite categorical CAELUM adaptation does not
implement a learned semantic kernel or prove arena coverage.

### REQ-V849-VICTRIS-5: Preserve 50 generations

Authenticate Exp10063 with SHA256
c3bdb2cb84eebd394afad16324aa90b8b0da6ef99ced87fc9f60ce637f66d77c.
Preserve its 49 version names and utility rows. Append v50_exp10077.
Fit synthetic Bradley-Terry strengths. Use independent seeds for calibration
and evaluation blocks. Emit 50 Conformal Elo rows, labeled as synthetic.
Only the external 1000 ms reply budget gates timing. If arena_sim is absent,
emit verdict_class null, zero heldout matches, and no arena strength claim.

### REQ-V849-VICTRIS-6: Qualify owned work

Use gate_policy current_milestone_only_v1. Find direct importers by AST.
Require current owned tests, all importing tests, ruff, strict mypy, spec links,
cold replay, adversarial verification, row consistency, and 100.0% owned statement
coverage with no exclusions. Clean and info verifier reports pass; warnings,
critical flags, and inconsistent reports fail. Recompute work on cold replay.
Reject changed source receipts, identity, checksums, and published reductions.
Keep the primary JSON below 10 MB. Hash large sidecars. Emit all requested identity,
clock, gate, controller, and coverage fields. Use seed 10077 and milestone 2026.12.849.
Run old tests once as bounded health after gates, within 300 seconds.
Record failures and timeouts. Health cannot affect readiness or verdicts.
Flush timestamped boundaries and subprocess heartbeats at most 60 seconds apart.

## Scenarios

- SCENARIO-V849-VICTRIS-1: Matching pins and score bits accept replay. Drift rejects it.
- SCENARIO-V849-VICTRIS-2: Severe errors have more weight than benign slips. Empty data abstains.
- SCENARIO-V849-VICTRIS-3: Sparse cells abstain. Dense low-loss cells certify. Hard cells differ.
- SCENARIO-V849-VICTRIS-4: Low matchability abstains. Disagreement abstains. Ambiguity clarifies.
- SCENARIO-V849-VICTRIS-5: Preserve 49 generations, append one, and keep offline evidence null.
- SCENARIO-V849-VICTRIS-6: All owned gates pass. Health failures do not change readiness.

## Sources

- https://arxiv.org/abs/2611.10611: Detent dispatch pinning.
- https://arxiv.org/abs/2612.11636: Implausibility and impact severity dimensions.
- https://arxiv.org/abs/2603.27403: Feature conditioning and PAC risk shrinkage.
- https://arxiv.org/abs/2611.10738: Matchability and uncertainty decomposition.

## Status

Specified before tests and implementation. The published result records validation.
