# V831 prospective FEVER energy decisions (Exp9838)

- **REQ-REPORT-9838-AUTH:** Authenticate Exp9830 authority, Exp9836 admission,
  their public protocol/roster/features, and frozen Exp9825/9812/9799 heads.
  Never open or hash the evaluator vault or decode TEST labels. Derive permitted
  labels only from the authenticated interleaved selection rule, orders 0:600.
- **SCENARIO-REPORT-9838-AUTH:** Reject vault paths and aliases, changed hashes,
  protocol/schema/identity/role drift, nonfinite features and TEST label requests.
- **REQ-REPORT-9838-FIT:** Fit eight TRAIN450 arms and retain four complete source
  heads without target fitting. Preserve Exp9830 features, TRAIN-only ddof0
  transforms, zero initialization, mean binary logloss plus .005 times squared
  nonintercept coefficients, L-BFGS-B ftol1e-12/gtol1e-7/maxiter2000, and
  temperature candidates [.5,1,2,4]. Nonlinear feature-map adaptations must be
  disclosed; do not claim full paper architecture reproduction.
- **SCENARIO-REPORT-9838-FIT:** Objective/gradient, constant columns, nonlinear
  maps, convergence rejection, donor permutation and frozen-head identity replay.
- **REQ-REPORT-9838-PURE:** Before accessing CAL labels or features for fitting,
  freeze four core heads and select temperatures with deterministic stratified
  five-fold OOF TRAIN450 logloss. Refit transforms and the KAN input head within
  each fold. No CAL or TEST values enter selection. Seal fold memberships and
  losses, with cal150_touched_before_cert=false and TEST access count zero.
- **SCENARIO-REPORT-9838-PURE:** Poisoned CAL/TEST records cannot affect OOF
  selection; reject any non-TRAIN row passed to fitting or OOF.
- **REQ-REPORT-9838-CERT:** Lane A is descriptive and claims no independent
  target certificate. Both lanes log SAFER-inspired CP with Bonferroni101,
  distinct SCoRE Eq4.1 marginal-risk e-values, and FST-CP for alpha .1/.2/.4.
  FST tests fixed thresholds .01:.01:.50 at delta .05 each, halts on the first
  failure (including an empty set), and never resumes; FWER is per arm/alpha
  under valid fixed-score binomial sampling, with no joint-arm/alpha guarantee.
  Lane A also logs PAC betting and legacy Hoeffding. Lane B reports conditional
  accepted-risk certificates only when CP actually passes; SCoRE concerns expected
  marginal deployment risk. Exchangeability is an assumption, not proven by no leak.
- **SCENARIO-REPORT-9838-CERT:** Reproduce the 0/69 Bonferroni cliff; prove
  first-failure stopping, empty-set rejection and SCoRE/PAC distinction.
- **REQ-REPORT-9838-SEAL:** SHA256-seal portable heads and both lanes' full900 and
  TEST300 predictions/policies. TECP, EPR/HalluField and Tail-CRC upper-tail
  admitted-feature diagnostics consume only TRAIN/CAL and do not alter heads.
  Emit required no-model provenance, phase times, rows and evidence receipts.
- **SCENARIO-REPORT-9838-SEAL:** Outside-checkout replay refits, reauthenticates,
  and rejects altered predictions, heads, seals, aggregates and code.
- **REQ-REPORT-9838-GATES:** current_milestone_only_v1 gates executed owned tests
  plus every AST importing test, 100% statements with zero exclusions, ruff,
  format, strict mypy, spec coverage, outside-checkout replay, adversarial
  max_severity0 and strict row lint before canonical publication. Missing checks
  fail closed. Run the full Python suite once after gates with a bounded timeout,
  recording failures/timeouts as affects_gate=false. Durations never gate quality.
- **SCENARIO-REPORT-9838-GATES:** Exercise CLI, gate failures, coverage accounting,
  importer discovery and health recording without inheriting historical gates.
