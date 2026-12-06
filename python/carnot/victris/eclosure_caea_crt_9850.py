"""REQ-VICTRIS-9850: finite-support research controls, not arena-strength evidence.

Rational enumeration proves the stated finite laws. CAEA uses observed synthetic
transition residuals, and CRT uses an analytic scalar model, not a trained LLM.
LACI provenance is 2611.37953; historical modules remain frozen.
"""

from __future__ import annotations

from fractions import Fraction as F
import itertools
import math
import random
from typing import Any

from carnot.victris import energy_bot as eb
from carnot.victris import victris_laci_cop_retro_9837 as v32

Json = dict[str, Any]
SEED = 832850
Controller = dict[tuple[int, ...], F]


def crc_controller() -> Controller:
    """Envelope CRC on two labels is small enough to certify without sampling."""
    return {
        d: F(3, 2) / (sum(F(z + 1, 2) for z in d) + 1)
        for d in itertools.combinations_with_replacement((0, 1), 2)
    }


def crc_slack(state: tuple[int, ...], controller: Controller) -> F:
    """Count repeated observations separately because each can be held out."""
    return F(3, 2) - sum(
        F(z + 1, 2) * controller[state[:i] + state[i + 1 :]] for i, z in enumerate(state)
    )


def recertify_crc(controller: Controller) -> Controller:
    """Spend each augmented state's slack equally, enforcing every possible label."""
    states = list(itertools.combinations_with_replacement((0, 1), 3))
    if (
        set(controller) != set(crc_controller())
        or any(not 0 <= w <= 1 for w in controller.values())
        or any(crc_slack(s, controller) < 0 for s in states)
    ):
        raise ValueError("invalid_crc_controller")
    return {
        d: min(
            F(1),
            *(
                w + crc_slack(tuple(sorted((*d, z))), controller) / (3 * F(z + 1, 2))
                for z in (0, 1)
            ),
        )
        for d, w in controller.items()
    }


def ebh_tails(values: list[F], alpha: F) -> Json:
    """Rank-specific budgets recover slack lost by the shared U-eBH multiplier."""
    if not values or not 0 < alpha < 1 or any(e < 0 for e in values):
        raise ValueError("invalid_ebh_inputs")
    ordered, n = sorted(values, reverse=True), len(values)
    tails = [
        min(F(1), alpha / n * (r * ordered[r - 1] + sum(ordered[r:]))) for r in range(1, n + 1)
    ]
    old = [
        min(F(1), alpha / n * max(k * ordered[k - 1] for k in range(r, n + 1)))
        for r in range(1, n + 1)
    ]
    probabilities = [
        1 - tails[0],
        *(tails[k] - (tails[k + 1] if k + 1 < n else 0) for k in range(n)),
    ]
    charges = [sum(probabilities[k] / k for k in range(r, n + 1)) for r in range(1, n + 1)]
    return dict(tails=tails, baseline_tails=old, probabilities=probabilities, charges=charges)


def eclosure_checks() -> list[Json]:
    """Exhaust all CRC multisets and a valid finite e-value law, not Monte Carlo."""
    baseline = crc_controller()
    refined = recertify_crc(baseline)
    rows: list[Json] = []
    for state in itertools.combinations_with_replacement((0, 1), 3):
        before, after = crc_slack(state, baseline), crc_slack(state, refined)
        rows.append(
            dict(
                family="crc_state",
                state=list(state),
                baseline_slack_exact=str(before),
                recertified_slack_exact=str(after),
                passed=0 <= after <= before,
            )
        )
    rows.append(
        dict(
            family="crc_strict_recovery",
            baseline={str(k): str(v) for k, v in baseline.items()},
            refined={str(k): str(v) for k, v in refined.items()},
            passed=any(refined[d] > baseline[d] for d in baseline),
        )
    )
    alpha = F(1, 5)
    for mask in range(8):
        fdr = F(0)
        strict, valid = False, True
        for values in itertools.product((F(0), F(1, 2), F(3, 2)), repeat=3):
            result = ebh_tails(list(values), alpha)
            order = sorted(range(3), key=lambda j: (-values[j], j))
            fdr += (
                sum(
                    result["probabilities"][k] * F(sum(bool(mask & (1 << j)) for j in order[:k]), k)
                    for k in range(1, 4)
                )
                / 27
            )
            valid &= all(
                c <= alpha * values[j] / 3 for c, j in zip(result["charges"], order, strict=True)
            )
            strict |= any(
                a > b for a, b in zip(result["tails"], result["baseline_tails"], strict=True)
            )
        rows.append(
            dict(
                family="ebh_null_state",
                null_mask=mask,
                fdr_exact=str(fdr),
                bound_exact=str(alpha * F(mask.bit_count(), 3)),
                evalue_mean_exact="2/3",
                law_states=27,
                strict_recovery=strict,
                passed=valid and strict and fdr <= alpha * F(mask.bit_count(), 3),
            )
        )
    return rows


def split_quantile(values: list[float], alpha: float) -> float:
    """An unattainable finite-sample rank retains full support during warmup."""
    if not 0 < alpha < 1 or any(not math.isfinite(v) for v in values):
        raise ValueError("invalid_quantile")
    rank = math.ceil((len(values) + 1) * (1 - alpha))
    return sorted(values)[rank - 1] if rank <= len(values) else math.inf


def caea_set(steps: list[float], threshold: float) -> list[int]:
    """Intersect longest eligible suffix and prefix, as in CAEA two-way filtration.

    Low transition-consistency mass marks suspicious steps in this toy scorer.
    Full intervals have infinite score and empty intervals zero by definition.
    """
    if (
        not steps
        or any(not math.isfinite(x) for x in steps)
        or math.isnan(threshold)
        or threshold < 0
    ):
        raise ValueError("invalid_trajectory")
    if threshold == math.inf:
        return list(range(len(steps)))
    weights = [1 / (1 + abs(x - 1)) for x in steps]
    n = len(steps)
    left = next(j for j in range(1, n + 1) if math.fsum(weights[j:]) <= threshold)
    right = next(j for j in range(n - 1, -1, -1) if math.fsum(weights[:j]) <= threshold)
    return list(range(left, right))


def caea_score(steps: list[float], decisive: int) -> float:
    """Labels choose calibration scores; prediction never receives those labels."""
    if not 0 <= decisive < len(steps):
        raise ValueError("invalid_decisive_step")
    weights = [1 / (1 + abs(x - 1)) for x in steps]
    return max(
        math.fsum(weights[decisive:]) if decisive else math.inf,
        math.fsum(weights[: decisive + 1]) if decisive + 1 < len(steps) else math.inf,
    )


def rollback(steps: list[float], retained: list[int]) -> list[float]:
    """Keep the committed prefix and replay later toy transitions from a snapshot."""
    if any(j < 0 or j >= len(steps) for j in retained):
        raise ValueError("invalid_rollback")
    start = min(retained, default=len(steps))
    return steps[:start] + [1.0] * (len(steps) - start)


def caea_checks() -> list[Json]:
    """Enumerate every held-out position to check exchangeable rank coverage."""
    trajectories = [[1.0, 1.0, float(3 + i), 1.0, 1.0] for i in range(20)]
    scores = [caea_score(x, 2) for x in trajectories]
    rows: list[Json] = []
    for i, steps in enumerate(trajectories):
        q = split_quantile(scores[:i] + scores[i + 1 :], 0.1)
        chosen = caea_set(steps, q)
        fixed = rollback(steps, chosen)
        rows.append(
            dict(
                family="caea_trajectory",
                trajectory_id=i,
                threshold=q,
                retained=chosen,
                covered=2 in chosen,
                repaired=fixed == [1.0] * 5,
                prefix_preserved=fixed[: min(chosen, default=5)] == steps[: min(chosen, default=5)],
                passed=not chosen or fixed[: min(chosen)] == steps[: min(chosen)],
            )
        )
    covered = sum(r["covered"] for r in rows)
    rows.append(
        dict(
            family="caea_exact_rank",
            covered_n=covered,
            evaluation_n=20,
            coverage_exact=str(F(covered, 20)),
            singleton_n=sum(len(r["retained"]) == 1 for r in rows),
            passed=F(covered, 20) >= F(9, 10) and any(r["repaired"] for r in rows),
        )
    )
    return rows


def binomial_p(k: int, n: int, alpha: F) -> F:
    """The exact lower tail tests unsafe Bernoulli risk without asymptotic bounds."""
    if not 0 <= k <= n or n < 1 or not 0 < alpha < 1:
        raise ValueError("invalid_binomial")
    return sum((F(math.comb(n, j)) * alpha**j * (1 - alpha) ** (n - j) for j in range(k + 1)), F(0))


def fixed_sequence(losses: list[list[int]], alpha: F, delta: F) -> int:
    """A first non-rejection stops the sequence, preventing post-hoc selection."""
    if (
        not losses
        or not 0 < delta < 1
        or any(not row or any(x not in (0, 1) for x in row) for row in losses)
        or len({len(row) for row in losses}) != 1
    ):
        raise ValueError("invalid_fixed_sequence")
    accepted = -1
    for j, row in enumerate(losses):
        if binomial_p(sum(row), len(row), alpha) > delta:
            break
        accepted = j
    return accepted


def crt_radius(theta: float, values: list[float], alpha: float = 0.1) -> tuple[float, float]:
    """Differentiate a scalar envelope-CRC radius so training pays its safety cost.

    Squared loss is bounded by (theta+1)^2/4 on this declared model domain.
    The returned derivative includes the dependence of calibration on theta.
    """
    if (
        not 0 <= theta <= 1
        or not values
        or any(x not in (-1, 1) for x in values)
        or not 0 < alpha <= 1
    ):
        raise ValueError("invalid_crt_domain")
    denominator = (sum((theta - x) ** 2 for x in values) + (theta + 1) ** 2) / 4
    derivative = (sum(theta - x for x in values) + theta + 1) / 2
    budget = alpha * (len(values) + 1)
    if denominator <= budget:
        return 0.0, 0.0
    return 1 - budget / denominator, budget * derivative / denominator**2


def review_actions(selected: int, count: int) -> list[int]:
    """A failed certificate sends every candidate to review instead of deleting it."""
    if count < 1 or not -1 <= selected < count:
        raise ValueError("invalid_review_actions")
    return list(range(count if selected < 0 else selected + 1))


def care_crt_checks() -> list[Json]:
    """Separate training, policy ordering and IID risk testing to avoid leakage."""
    train = [1.0, 1.0, -1.0, 1.0] * 4
    folds: list[Json] = []
    thetas = []
    for fold in range(4):
        heldout = [i for i in range(16) if i % 4 == fold]
        fitting = [i for i in range(16) if i not in heldout]
        cal_ids, pred_ids = fitting[::2], fitting[1::2]
        theta = 0.3
        history = []
        for _ in range(12):
            lam, gradient = crt_radius(theta, [train[i] for i in cal_ids])
            objective = lam + 0.1 * sum((theta - train[i]) ** 2 for i in pred_ids) / len(pred_ids)
            history.append(objective)
            gradient += 0.2 * sum(theta - train[i] for i in pred_ids) / len(pred_ids)
            theta = min(1.0, max(0.0, theta - 0.05 * gradient))
        thetas.append(theta)
        folds.append(
            dict(
                fold=fold,
                fit_ids=fitting,
                calibration_ids=cal_ids,
                prediction_ids=pred_ids,
                heldout_ids=heldout,
                theta=theta,
                objective_before=history[0],
                objective_after=history[-1],
                oof_score=split_quantile([(theta - train[i]) ** 2 / 4 for i in heldout], 0.25),
            )
        )
    theta = sum(thetas) / 4
    # This fresh calibration family is independent of every training fold.
    risks = [F(0), F(1, 10), F(3, 10), F(1, 2)]
    oof = [row["oof_score"] for row in folds]
    ordering = sorted(range(4), key=lambda j: (split_quantile([r * j / 3 for r in oof], 0.25), j))
    alpha, delta, n = F(3, 10), F(1, 10), 12
    mass, fwer, count = F(0), F(0), 0
    empty_sets = 0
    for a in range(n + 1):
        for b in range(n - a + 1):
            for c in range(n - a - b + 1):
                counts = [a, b, c, n - a - b - c]
                probability = F(
                    math.factorial(n), math.prod(math.factorial(k) for k in counts)
                ) * math.prod(
                    p**k for p, k in zip((F(1, 10), F(1, 5), F(1, 5), F(1, 2)), counts, strict=True)
                )
                failures = [0, a, a + b, a + b + c]
                losses = [[1] * failures[j] + [0] * (n - failures[j]) for j in ordering]
                selected = fixed_sequence(losses, alpha, delta)
                empty_sets += int(not review_actions(selected, 4))
                mass += probability
                fwer += probability * int(
                    selected >= 0 and any(risks[ordering[j]] >= alpha for j in range(selected + 1))
                )
                count += 1
    fallback = fixed_sequence([[1] * n] * 4, alpha, delta)
    rows = [
        dict(
            family="exact_fwer",
            fwer_exact=str(fwer),
            delta_exact=str(delta),
            probability_mass_exact=str(mass),
            enumerated_histograms=count,
            policy_risks_exact=[str(r) for r in risks],
            ordering=ordering,
            calibration_n=n,
            assumption="IID documents; nested Bernoulli losses from common Uniform(0,1); order frozen on independent training",
            passed=mass == 1 and fwer <= delta,
        )
    ]
    rows.append(
        dict(
            family="zero_empty_set_cliff",
            rejected_family=fallback == -1,
            fallback="predeclared_zero_risk_review_all",
            empty_sets_n=empty_sets,
            fallback_actions=review_actions(fallback, 4),
            passed=fallback == -1 and empty_sets == 0,
        )
    )
    rows.append(
        dict(
            family="crt_oof_training",
            folds=folds,
            frozen_theta=theta,
            inference_model="analytic_scalar_squared_loss",
            passed=all(
                not set(r["fit_ids"]) & set(r["heldout_ids"])
                and r["objective_after"] < r["objective_before"]
                for r in folds
            ),
        )
    )
    max_risk = 0.0
    for state in itertools.product((-1.0, 1.0), repeat=5):
        heldout_losses = [
            (theta - x) ** 2 / 4 * (1 - crt_radius(theta, list(state[:i] + state[i + 1 :]))[0])
            for i, x in enumerate(state)
        ]
        max_risk = max(max_risk, sum(heldout_losses) / 5)
    rows.append(
        dict(
            family="crt_fresh_crc",
            augmented_states=32,
            max_expected_risk=max_risk,
            alpha=0.1,
            passed=max_risk <= 0.1 + 1e-12,
        )
    )
    return rows


class Policy:
    """Apply a fresh binary-risk gate to v32; uncertain cases retain legal actions.

    Synthetic zero-loss calibration is a fixture, not a claim about arena risk.
    Released feedback still updates the frozen predecessor's online controllers.
    """

    def __init__(self) -> None:
        self.base = v32.Policy()
        self.accepted = fixed_sequence([[0] * 12], F(3, 10), F(1, 10))
        self.last_utility = 0.0
        self.routes: list[str] = []

    def decide(self, obs: Json, hello: Json) -> Json:
        """Keep the full legal set available when a learned choice is refused."""
        inherited = self.base.decide(obs, hello)
        clean = eb.sanitize_observation(obs)
        turns = eb.generate_candidate_turns(clean)
        energies = [
            float(
                eb.score_candidate_energy(
                    eb.extract_candidate_features(clean, turn), eb.default_energy_params()
                )
            )
            for turn in turns
        ]
        use = self.accepted >= 0 and inherited in turns
        chosen = (
            turns.index(inherited) if use else min(range(len(turns)), key=lambda j: energies[j])
        )
        self.routes.append("certified_fixture" if use else "legal_fallback")
        self.last_utility = -energies[chosen]
        return dict(turns[chosen])

    def observe(self, value: float) -> None:
        """Only released values reach the predecessor's pending predictions."""
        self.base.observe(value)


def conformal_elo(versions: list[str], utilities: list[list[float]]) -> Json:
    """Fit synthetic Bradley-Terry outcomes and predict independent future blocks.

    Generation indices never add utility. The intervals have marginal future
    synthetic-block coverage under IID sampling, not arena-strength coverage.
    """
    if (
        len(versions) != 33
        or len(set(versions)) != 33
        or len(utilities) != 33
        or any(not row or any(not math.isfinite(v) for v in row) for row in utilities)
    ):
        raise ValueError("invalid_elo_archive")
    print("[exp9850] phase=elo_before", flush=True)
    strengths = [math.fsum(row) / len(row) for row in utilities]
    rng = random.Random(SEED + 5000)
    logistic = v32.v31.v30.logistic
    pairs = list(itertools.combinations(range(33), 2))
    matchups: list[Json] = [
        dict(
            player_a=versions[i],
            player_b=versions[j],
            wins_a=sum(
                rng.random() < logistic((strengths[i] - strengths[j]) / 0.8) for _ in range(64)
            ),
            n=64,
        )
        for i, j in pairs
    ]
    fitted = [0.0] * 33
    for _ in range(80):
        gradient = [0.0] * 33
        for (i, j), row in zip(pairs, matchups, strict=True):
            error = row["wins_a"] / 64 - logistic(fitted[i] - fitted[j])
            gradient[i] += error
            gradient[j] -= error
        fitted = [v + 0.1 * g / 32 for v, g in zip(fitted, gradient, strict=True)]
    cal_rng, eval_rng = random.Random(SEED + 6000), random.Random(SEED + 7000)
    calibration: list[Json] = []
    evaluation: list[Json] = []
    ratings: list[Json] = []
    for i, version in enumerate(versions):
        opponents = [j for j in range(33) if j != i]
        actual = math.fsum(logistic((strengths[i] - strengths[j]) / 0.8) for j in opponents) / 32
        center = (
            64 * math.fsum(logistic(fitted[i] - fitted[j]) for j in opponents) / 32 + 0.5
        ) / 65
        cal = [(sum(cal_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(31)]
        test = [(sum(eval_rng.random() < actual for _ in range(64)) + 0.5) / 65 for _ in range(64)]
        radius = split_quantile([abs(y - center) for y in cal], 0.1)
        lower, upper = max(0.5 / 65, center - radius), min(64.5 / 65, center + radius)
        ratings.append(
            dict(
                version=version,
                elo=1000 + 400 * math.log10(center / (1 - center)),
                interval_lower=1000 + 400 * math.log10(lower / (1 - lower)),
                interval_upper=1000 + 400 * math.log10(upper / (1 - upper)),
                conformal_radius=radius,
                covered_n=sum(lower <= y <= upper for y in test),
                evaluation_n=64,
            )
        )
        calibration.extend(
            dict(case_id=f"cal:{i}:{k}", version=version, value=y) for k, y in enumerate(cal)
        )
        evaluation.extend(
            dict(case_id=f"eval:{i}:{k}", version=version, value=y) for k, y in enumerate(test)
        )
        if (i + 1) % 8 == 0:
            print(f"[exp9850] phase=elo generation={i + 1}/33", flush=True)
    print("[exp9850] phase=elo_after", flush=True)
    return dict(
        evidence_scope="offline_synthetic_elo_not_arena_strength",
        ratings=ratings,
        matchups=matchups,
        calibration_traces=calibration,
        evaluation_traces=evaluation,
        calibration_seed=SEED + 6000,
        evaluation_seed=SEED + 7000,
        calibration_n=33 * 31,
        evaluation_n=33 * 64,
        block_size=64,
        interval_assumption="IID future smoothed 64-match blocks; marginal per generation",
        passed=len(matchups) == 528 and all(math.isfinite(r["elo"]) for r in ratings),
    )
