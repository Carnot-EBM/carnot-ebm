# Prospective PRMBench energy heads (Exp9868, V833)

## REQ-REPORT-9868-AUTH — public custody and restricted labels

Authenticate Exp9861 retention, Exp9862 public protocol/seal/roster and Exp9867
static views by SHA256. Require exactly 600 independent question identities in
sealed order: TRAIN300, CAL100, TEST200. Reject evaluator paths and symlink
aliases before hashing or decoding. Derive parity targets for TRAIN300 and
CAL100 only, after authenticating the public seal. Never derive TEST targets or
open/hash the evaluator vault, raw labeled source, or generator weights.

## REQ-REPORT-9868-FIT — eight fits and five frozen transfers

Fit localized_contrastive_energy, probability_length_rich, combined_rich,
legacy_raw_energy, energy_donor, length_only, kan_tsl_energy and svgp_kan_energy
on TRAIN300 with TRAIN-only transforms and the sealed ridge logistic objective.
Combined features contain length once. Donor labels use a recorded deterministic
TRAIN-only permutation. Length-only uses only the shared length column.
Authenticate FEVER localized/combined, QA localized, dialogue localized and
general localized source heads; preserve source coefficients and transforms.
Retain their original calibration for zero-shot transfer predictions.

KAN uses a fixed cubic spline energy-gap adaptation anchored to KAN-TSL
(2503.01195) and KAEM (2506.14167); this is neither joint TSL training nor a
generative KAEM reproduction. Sparse GP uses fixed whitened additive inducing
features (2512.05306), ridge point coefficients, no variational ELBO/posterior.

## REQ-REPORT-9868-PURE — freeze all TRAIN choices before CAL access

Refit every transform, primary input head and dependent head within each of five
TRAIN folds. Assign folds round-robin within each sealed parity class. Choose
temperatures from [0.5,1,2,4] by pooled OOF logloss, ascending ties. Freeze the
13 ascending quantiles [0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,
0.60,0.70,0.80,0.90] of calibrated TRAIN OOF scores, retaining first ties.
Frozen transfer heads receive TRAIN-only target temperatures in Lane B, with
their original source calibration retained separately. No CAL scores or labels
may choose these temperatures or sequences. Seal this freeze in the access audit.

## REQ-REPORT-9868-CERT — separate risk guarantees

Lane A uses CAL100 temperatures for target fits, source calibration for zero-shot
transfers, fixed typed cuts accept<=0.1/reject>=0.9, grid-adjusted SAFER CP,
SCoRE Eq4.1 marginal e-values, and SCRC Hoeffding for alpha=[0.1,0.2,0.4].
Its CAL reuse is descriptive; no independent target certificate is claimed.

Lane B tests the TRAIN-frozen quantile sequence on CAL100, stopping at the first
CP failure, including an empty accepted set. Report factor-one per arm/alpha
results at delta=.05, and separately the sealed protocol's family delta
.05/(13*3); neither sequence pays a threshold-grid divisor. TRAIN quantiles
cannot guarantee nonempty CAL support. Any binomial guarantee assumes iid
accepted errors, which balanced corpus selection does not establish.

Implement Bai & Ramdas 2610.35821 Algorithm 1 on the finite known loss family
y*1(p<=threshold), including a safe abstain endpoint. Enumerate all score-rank
cells and binary hypothetical labels, calculate all augmented leave-one-out
losses and equal-share slack, and enlarge normalized-loss e-values. Select the
largest feasible threshold while preserving the CRC baseline. Report expected
wrong-submission loss separately from conditional accepted-risk CP; finite
exchangeability is an assumption. Deterministic binary losses may yield equal
decisions despite strictly enlarged e-values; never claim uniform CP tightening.

## REQ-REPORT-9868-SEAL — portable, label-free prediction custody

Seal heads, full600 predictions, test200 predictions and a binding prediction
seal with SHA256 references. Every item carries all 13 Lane A and Lane B
predictions and policy acceptances, without outcomes. Cold replay outside the
checkout authenticates operands, refits deterministically and compares heads,
policies, predictions, audit, seal and aggregate scientific claims. Reject
rehashed tampering. No imports or mutable state from Exp9869.

## REQ-REPORT-9868-GATES — current code gates, bounded historical health

Readiness requires actual passing owned/importer pytest, 100.0% statement
coverage of both production files with zero exclusions, ruff, format, strict
mypy, spec coverage, AST importer inventory, outside-checkout cold replay,
adversarial verifier severity zero and strict row consistency. Missing checks
fail closed. Run the full Python suite once after gates with a process safety
timeout; record every failure/timeout and affects_gate=false. Measurements of
wall time never determine readiness. Publish the requested complete artifact
with current_milestone_only_v1, real timings and no-model identity.

SCENARIO-REPORT-9868-AUTH: aliases, changed roster/features/protocol are rejected.
SCENARIO-REPORT-9868-PURE: fold isolation and CAL perturbations preserve freezes.
SCENARIO-REPORT-9868-CERT: empty support stops; augmented budgets sum correctly.
SCENARIO-REPORT-9868-SEAL: replay rejects altered predictions and rehashed claims.
