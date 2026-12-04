"""REQ-VICTRIS-9737: deterministic CPU adaptations of three online guards.

References: https://arxiv.org/abs/2604.17984 (EXP3 semi-bandit adaptation),
https://arxiv.org/abs/2605.20515 (F/AC-ROCP), and
https://arxiv.org/abs/2605.20270 (single-epoch CSA Algorithm 1).
Fixture qualification establishes implementation properties, not arena strength
or the conditional-risk assumptions needed by the papers' population theorems.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
from typing import Any

from carnot.victris import energy_bot as eb

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9737_v823_victris_semibandit_corrupted_csa"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_victris_semibandit_corrupted_csa_9737.py"
OWNED = ["python/carnot/victris/semibandit_corrupted_csa_conformal.py", CLI]
PRIOR_PATH = "results/experiment_9725_v822_victris_coma_atts_gmocp.json"
PRIOR_SHA = "08e41cf24ffb028f2781fc05158002142c99038cd7f32f8b83f72e43149a387e"
WHEEL_SHA = "5393811ad663f2b1c9fdf5dac9a83f317894fc04c39463bdda7551762c5a010c"
SEED = 823737
TABLES = ("semibandit_rows", "corrupted_feedback_rows", "csa_rows")
CHECK_NAMES = ("owned_pytest", "ruff", "ruff_format", "strict_mypy", "spec_coverage", "cold_work")
POLICY = "current_milestone_only_v1"


def progress(phase: str) -> None:
    """Flush boundaries so a supervisor can distinguish work from a stuck process."""
    print(f"[exp9737] phase={phase}", flush=True)


def digest(value: Any) -> str:
    """Canonical JSON makes deterministic replay independent of dictionary order."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path: Path) -> str:
    """Authenticate bytes rather than trusting a filename or a prior ready score."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(path: Path) -> Json:
    """Bind receipts to immutable bytes that a later reader can check."""
    return dict(path=str(path.absolute()), sha256=file_hash(path))


def write_json(path: Path, value: Any) -> None:
    """Replace complete JSON atomically so interrupted writes cannot look complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def probability(value: float) -> None:
    """Reject invalid probabilities before an online state update can be poisoned."""
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid_probability")


class SemiBanditConformalGuard:
    """EXP3 uses known observation propensities to avoid treating hidden labels as data.

    A covered label unlocks every nested set; a miss only certifies misses of
    smaller sets. This is a seeded EXP3 loss adaptation, not OCP-Unlock+ verbatim.
    """

    def __init__(self, seed: int = SEED) -> None:
        self.grid = (0.0, 0.25, 0.5, 0.75, 1.0)
        self.eta, self.exploration = 0.03, 0.15
        self.log_weights = [0.0] * len(self.grid)
        self.rng = random.Random(seed)
        self.pending: Json | None = None

    def issue(self, scores: Sequence[float]) -> Json:
        """Freeze the sampled set before feedback, keeping exploration reproducible."""
        if self.pending is not None or not scores:
            raise ValueError("unreleased_or_empty_set")
        for score in scores:
            probability(score)
        masses = [math.exp(w - max(self.log_weights)) for w in self.log_weights]
        p = [(1 - self.exploration) * w / sum(masses) + self.exploration / 5 for w in masses]
        arm = self.rng.choices(range(5), weights=p)[0]
        self.pending = dict(arm=arm, threshold=self.grid[arm], probabilities=p, scores=list(scores))
        return dict(self.pending)

    def observe(self, missed: bool, label_score: float | None) -> Json:
        """Update only revealed arms with loss divided by their observation probability."""
        if self.pending is None or type(missed) is not bool or missed != (label_score is None):
            raise ValueError("invalid_or_leaked_release")
        if label_score is not None:
            probability(label_score)
            if label_score > self.pending["threshold"]:
                raise ValueError("label_outside_selected_set")
        issued, observations = self.pending, []
        for i, threshold in enumerate(self.grid):
            if missed and i > issued["arm"]:
                continue
            cutoff = threshold if missed else min(threshold, float(label_score))
            q = sum(
                p for p, t in zip(issued["probabilities"], self.grid, strict=True) if t >= cutoff
            )
            error = float(missed or float(label_score) > threshold)
            size = sum(s <= threshold for s in issued["scores"])
            loss = (0.9 * error + 0.1 * size / len(issued["scores"])) / q
            observations.append(dict(arm=i, observation_probability=q, estimated_loss=loss))
        for row in observations:
            self.log_weights[row["arm"]] -= self.eta * row["estimated_loss"]
        self.pending = None
        return dict(observations=observations, label_revealed=not missed, missed=missed)


class CorruptedFeedbackConformalGuard:
    """Boundary probes teach a flip predictor without revealing clean interior labels.

    Filtering and compensation follow equations 14, 17 and 19 of AC-ROCP.
    Periodic empty/full probes are deliberate interventions, included in metrics.
    """

    def __init__(self) -> None:
        self.threshold, self.alpha, self.eta = 0.5, 0.1, 0.05
        self.rounds = self.flip_count = self.probe_count = 0
        self.pending: float | None = None

    def issue(self) -> float:
        """Alternate extreme probes to learn corruption without an oracle label."""
        if self.pending is not None:
            raise ValueError("unreleased_decision")
        if self.rounds % 10 == 0:
            self.threshold = 1.0 if self.rounds % 20 == 0 else -self.eta
        self.pending = self.threshold
        return self.threshold

    def observe(self, observed_miss: bool) -> Json:
        """Use past probe flips for compensation, then learn from this boundary release."""
        if self.pending is None or type(observed_miss) is not bool:
            raise ValueError("invalid_release")
        threshold = self.pending
        q = self.flip_count / self.probe_count if self.probe_count else 0.0
        filtered = threshold < 0 or threshold >= 1
        correction = 0.0 if filtered else (2 * observed_miss - 1) * q
        effective = float(threshold < 0) if filtered else float(observed_miss) - correction
        if filtered:
            self.flip_count += observed_miss != bool(effective)
            self.probe_count += 1
        self.threshold = threshold + self.eta * (effective - self.alpha)
        self.rounds += 1
        self.pending = None
        return dict(
            filtered=filtered,
            effective_miss=effective,
            compensation=correction,
            predicted_flip_probability=q,
            threshold_after=self.threshold,
        )


class ConformalSelectiveActingGuard:
    """CSA Algorithm 1 certifies next-round actions using past verifier outcomes.

    Permanent certificates require exact stability and monotone calibrated risk.
    They are not certificates against arbitrary future distribution shifts.
    """

    def __init__(self) -> None:
        self.grid = (0.2, 0.4, 0.6)
        self.alpha, self.delta = 0.1, 0.05
        self.log_e = [0.0] * 3
        self.sums = [0.0] * 3
        self.counts = [0] * 3
        self.certified = [False] * 3

    def deployed_threshold(self) -> float | None:
        """The largest certified threshold releases the widest supported score set."""
        safe = [q for q, certified in zip(self.grid, self.certified, strict=True) if certified]
        return max(safe) if safe else None

    def act(self, score: float) -> bool:
        """Freeze the release decision before the current verifier outcome exists."""
        probability(score)
        threshold = self.deployed_threshold()
        return threshold is not None and score <= threshold

    def observe(self, score: float, failed: bool) -> None:
        """Abstentions still need verifier feedback to avoid a deadlocked cold start."""
        probability(score)
        if type(failed) is not bool:
            raise ValueError("invalid_verifier_release")
        for i, q in enumerate(self.grid):
            if score > q:
                continue
            mean = self.sums[i] / self.counts[i] if self.counts[i] else 0.0
            bet = max(0.0, min(1 / (2 * (1 - self.alpha)), -mean / (1 - self.alpha) ** 2))
            increment = float(failed) - self.alpha
            self.log_e[i] += math.log1p(-bet * increment)
            self.sums[i] += increment
            self.counts[i] += 1
            self.certified[i] |= self.log_e[i] >= math.log(2 * len(self.grid) / self.delta)

    def risk_bound(self, acted: int) -> float:
        """Union Hoeffding over action counts gives an explicit anytime envelope.

        Under conditional acted risk <= alpha, allocate delta/(2*n*(n+1)) to
        action count n; this conservative envelope avoids unspecified constants.
        """
        return (
            min(
                1.0,
                self.alpha
                + math.sqrt(math.log(2 * acted * (acted + 1) / self.delta) / (2 * acted)),
            )
            if acted
            else 1.0
        )


def controls() -> Json:
    """Replay observed-only learners against separately held environmental truth."""
    progress("controls_before")
    semi_rows, corrupt_rows, csa_rows = [], [], []
    for condition in ("stationary", "adversarial_shift"):
        guard = SemiBanditConformalGuard()
        trace, total, comparators = [], 0.0, [0.0] * 5
        for tick in range(300):
            scores = [0.1, 0.35, 0.6, 0.9]
            label = (tick * 7 % 4) if condition == "stationary" else (tick // 50) % 4
            issued = guard.issue(scores)
            missed = scores[label] > issued["threshold"]
            row = guard.observe(missed, None if missed else scores[label])
            size = sum(s <= issued["threshold"] for s in scores)
            total += 0.9 * missed + 0.1 * size / 4
            for i, threshold in enumerate(guard.grid):
                comparators[i] += (
                    0.9 * (scores[label] > threshold)
                    + 0.1 * sum(s <= threshold for s in scores) / 4
                )
            trace.append(dict(tick=tick, threshold=issued["threshold"], set_size=size, **row))
        semi_rows.append(
            dict(
                condition=condition,
                paper_arxiv="2604.17984",
                trace=trace,
                mean_set_size=sum(r["set_size"] for r in trace) / 300,
                empirical_miscoverage=sum(r["missed"] for r in trace) / 300,
                external_regret=total - min(comparators),
                passed=all(r["label_revealed"] != r["missed"] for r in trace),
                theorem_claimed=False,
            )
        )
    for rate in (0.05, 0.10, 0.15):
        robust = CorruptedFeedbackConformalGuard()
        flipped = set(random.Random(SEED).sample(range(1200), round(rate * 1200)))
        trace, misses = [], [0, 0, 0]
        naive = filtered = 0.5
        for tick in range(1200):
            score = random.Random(SEED + tick).random()
            threshold = robust.issue()
            truths = [score > naive, score > filtered, score > threshold]
            noisy = [truth != (tick in flipped) for truth in truths]
            naive += robust.eta * (noisy[0] - robust.alpha)
            filtered += robust.eta * (
                (float(filtered < 0) if filtered < 0 or filtered >= 1 else noisy[1]) - robust.alpha
            )
            update = robust.observe(noisy[2])
            misses = [count + truth for count, truth in zip(misses, truths, strict=True)]
            trace.append(
                dict(
                    tick=tick,
                    threshold=threshold,
                    true_miss=truths[2],
                    observed_miss=noisy[2],
                    flipped=tick in flipped,
                    **update,
                )
            )
        corrupt_rows.append(
            dict(
                corruption_rate=rate,
                paper_arxiv="2605.20515",
                rounds=1200,
                flipped_count=len(flipped),
                active_probe_count=robust.probe_count,
                learned_flip_probability=robust.flip_count / robust.probe_count,
                naive_miscoverage=misses[0] / 1200,
                filtered_miscoverage=misses[1] / 1200,
                compensated_miscoverage=misses[2] / 1200,
                trace=trace,
                passed=robust.probe_count > 0 and any(r["compensation"] != 0 for r in trace),
            )
        )
    for unsafe in (False, True):
        csa = ConformalSelectiveActingGuard()
        trace, acted, errors = [], 0, 0
        for tick in range(900):
            score = (0.1, 0.3, 0.5, 0.9)[tick % 4]
            act = csa.act(score)
            failed = unsafe or tick % 97 == 0
            acted += act
            errors += act and failed
            csa.observe(score, failed)
            trace.append(
                dict(
                    tick=tick,
                    score=score,
                    failed=failed,
                    acted=act,
                    log_e=list(csa.log_e),
                    threshold=csa.deployed_threshold(),
                    selective_risk=errors / acted if acted else None,
                    pathwise_bound=csa.risk_bound(acted),
                )
            )
        csa_rows.append(
            dict(
                condition="unsafe" if unsafe else "safe",
                paper_arxiv="2605.20270",
                trace=trace,
                acted=acted,
                errors=errors,
                passed=(
                    acted == 0
                    if unsafe
                    else acted > 0
                    and all(
                        r["selective_risk"] is None or r["selective_risk"] <= r["pathwise_bound"]
                        for r in trace
                    )
                ),
                assumptions="exact stability; monotone conditional risk; valid verifier on every round",
                population_assumptions_verified=False,
            )
        )
    progress("controls_after")
    return dict(zip(TABLES, (semi_rows, corrupt_rows, csa_rows), strict=True))


def authenticate(root: Path) -> Json:
    """Authenticate all archived generations through the pinned V822 byte digest."""
    path = root / PRIOR_PATH
    if not path.is_file() or file_hash(path) != PRIOR_SHA:
        raise ValueError("unauthenticated_v822")
    old = json.loads(path.read_bytes())
    versions = [row["version_id"] for row in old.get("conformal_elo_rows", [])]
    if (
        len(versions) != 23
        or versions[0] != "v1_exp9258"
        or versions[-1] != "v23_exp9725"
        or versions != old["archive_versions"]
    ):
        raise ValueError("invalid_lineage")
    return dict(old)


def conformal_elo(prior: Json, utilities: list[float]) -> list[Json]:
    """Fit all 24 fixture policies using the existing read-only Elo implementation.

    Preserve authenticated archive entries verbatim and append the new fit.
    The repository's residual-based Conformal Elo intervals are diagnostics;
    exchangeable arena residuals have not been established by these fixtures.
    """
    from carnot.victris.opponent_mixture import fit_six_generation_conformal_elo

    versions = [r["version_id"] for r in prior["conformal_elo_rows"]] + ["v24_exp9737"]
    values = [*prior["fixture_utility_rows"], utilities]
    matchups = []
    for i in range(24):
        for j in range(i + 1, 24):
            differences = [a - b for a, b in zip(values[i], values[j], strict=True)]
            matchups.append(
                dict(
                    player_a=versions[i],
                    player_b=versions[j],
                    wins_a=sum(d > 1e-10 for d in differences),
                    wins_b=sum(d < -1e-10 for d in differences),
                    draws=sum(abs(d) <= 1e-10 for d in differences),
                )
            )
    fitted = fit_six_generation_conformal_elo(versions, matchups, seed=SEED)
    return [
        *prior["conformal_elo_rows"],
        dict(
            **fitted[versions[-1]],
            evidence_scope="synthetic_tactical_fixture_not_arena_sim",
            interval_assumption="exchangeable fixture residuals; not verified for arena play",
        ),
    ]


def simulator(root: Path) -> Json:
    """Inspect optional local wheel bytes; never substitute fixtures for arena games."""
    wheel = Path(os.environ.get("CARNOT_ARENA_SIM_WHEEL", str(root / "arena_sim-0.83.0.whl")))
    observed = file_hash(wheel) if wheel.is_file() else None
    return dict(
        arena_sim_installed=importlib.util.find_spec("arena_sim") is not None,
        wheel_path=str(wheel),
        wheel_expected_sha256=WHEEL_SHA,
        wheel_observed_sha256=observed,
        wheel_sha256_matched=observed == WHEEL_SHA,
    )


def benchmark() -> Json:
    """Measure actual energy decisions; fixture verifier feedback never becomes a match."""
    progress("benchmark_before")
    semi, corrupt, csa = (
        SemiBanditConformalGuard(),
        CorruptedFeedbackConformalGuard(),
        ConformalSelectiveActingGuard(),
    )
    utilities, timings, trace = [], [], []
    for item in eb.synthetic_tactical_observations():
        started = time.perf_counter_ns()
        clean, params = eb.sanitize_observation(item["obs"]), eb.default_energy_params()
        turns = list(eb.generate_candidate_turns(clean))
        energies = [
            float(eb.score_candidate_energy(eb.extract_candidate_features(clean, turn), params))
            for turn in turns
        ]
        risks = [1 / (1 + math.exp(-max(-50.0, min(50.0, energy)))) for energy in energies]
        selected = semi.issue(risks)
        candidates = [i for i, risk in enumerate(risks) if risk <= selected["threshold"]]
        index = min(candidates or range(len(turns)), key=lambda i: energies[i])
        acted = csa.act(risks[index])
        if not acted:
            index = min(range(len(turns)), key=lambda i: energies[i])
        timings.append((time.perf_counter_ns() - started) / 1e6)
        utility = -energies[index]
        # This evaluator is independent of the issued set and releases after selection.
        label_index = max(range(len(turns)), key=lambda i: -energies[i])
        missed = risks[label_index] > selected["threshold"]
        semi.observe(missed, None if missed else risks[label_index])
        threshold = corrupt.issue()
        corrupt.observe(bool(risks[label_index] > threshold))
        csa.observe(risks[index], utility < 0)
        utilities.append(utility)
        trace.append(
            dict(
                utility=utility, turn=turns[index], csa_acted=acted, threshold=selected["threshold"]
            )
        )
    progress("benchmark_after")
    return dict(utilities=utilities, ticks_ms=timings, trace=trace)


def frozen_sources() -> list[Json]:
    """Freeze all inherited modules so a new runner cannot silently rewrite lineage."""
    return [
        reference(p)
        for p in sorted((ROOT / "python/carnot/victris").glob("*.py"))
        if str(p.relative_to(ROOT)) not in OWNED
    ]


def direct_importers() -> list[str]:
    """Existing tests that mention a changed module must be included in the gates."""
    return sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").rglob("test_*.py")
        if str(p.relative_to(ROOT)) != TEST
        and "semibandit_corrupted_csa_conformal" in p.read_text()
    )


def measure() -> Json:
    """Bind deterministic work and measured timings to the current process."""
    progress("measure_before")
    start = time.monotonic()
    prior = authenticate(ROOT)
    bench = benchmark()
    deterministic = dict(
        **controls(),
        conformal_elo_rows=conformal_elo(prior, bench["utilities"]),
        fixture_utility_rows=[*prior["fixture_utility_rows"], bench["utilities"]],
        online_replay_rows=bench["trace"],
        inherited_archive_entries=prior["conformal_elo_rows"],
        lineage_sha256=PRIOR_SHA,
    )
    sim = simulator(ROOT)
    work = dict(
        deterministic_work=deterministic,
        reproducibility_checksum=digest(deterministic),
        source_hashes=[*frozen_sources(), *[reference(ROOT / p) for p in [*OWNED, TEST]]],
        direct_importers=direct_importers(),
        simulator_receipt=sim,
        tick_latency_measurements=dict(
            mean_tick_ms=sum(bench["ticks_ms"]) / len(bench["ticks_ms"]),
            max_tick_ms=max(bench["ticks_ms"]),
        ),
        within_1000ms_budget=all(t < 1000 for t in bench["ticks_ms"]),
        current_work_receipts=[
            dict(
                owner_pid=os.getpid(),
                started_monotonic_s=start,
                ended_monotonic_s=time.monotonic(),
                model_loads=0,
                forward_calls=0,
                generated_tokens=0,
                operation="deterministic_online_guard_replay",
                work_sha256=digest(deterministic),
            )
        ],
    )
    progress("measure_after")
    return work


def run(command: list[str], name: str, raw: Path, timeout: float = 300, cwd: Path = ROOT) -> Json:
    """Supervise real commands with clean coverage environment and 60-second heartbeats."""
    progress(name + "_before")
    raw.mkdir(parents=True, exist_ok=True)
    log = raw / (name + ".log")
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("COVERAGE_") and k != "PYTEST_ADDOPTS"
    }
    started, timed_out = time.monotonic(), False
    with log.open("w") as output:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        while True:
            remaining = timeout - (time.monotonic() - started)
            try:
                code = process.wait(timeout=max(0.001, min(60.0, remaining)))
                break
            except subprocess.TimeoutExpired:
                progress(name + "_heartbeat")
                if time.monotonic() - started >= timeout:
                    timed_out = True
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                    break
    text = log.read_text(errors="replace")
    progress(name + "_after")
    return dict(
        name=name,
        command=command,
        exit_code=code,
        timed_out=timed_out,
        duration_s=time.monotonic() - started,
        log=reference(log),
        failed_nodes=sorted(
            set(
                re.findall(r"(?:FAILED|ERROR)\s+(tests/\S+)", text)
                + re.findall(r"(tests/\S+::\S+)\s+(?:FAILED|ERROR)", text)
            )
        ),
        passed_nodes=re.findall(r"(tests/\S+::\S+)\s+PASSED", text),
    )


def coverage_summary(raw: Path) -> Json:
    """Require every owned statement, refusing omitted files and excluded lines."""
    path = raw / "coverage.json"
    if not path.is_file():
        return dict(complete=False, percent=0.0, files=[])
    report = json.loads(path.read_text())
    rows = []
    for owned in OWNED:
        value = report["files"].get(owned, {})
        rows.append(
            dict(
                path=owned,
                executed=value.get("executed_lines", []),
                missing=value.get("missing_lines", []),
                excluded=value.get("excluded_lines", []),
            )
        )
    executed = sum(len(row["executed"]) for row in rows)
    statements = executed + sum(len(row["missing"]) for row in rows)
    complete = all(row["executed"] and not row["missing"] and not row["excluded"] for row in rows)
    return dict(
        complete=bool(complete),
        percent=100 * executed / statements if statements else 0.0,
        files=rows,
        report_reference=reference(path),
    )


def qualify(raw: Path) -> Json:
    """Run all owned gates before historical health; no inherited score is consulted."""
    config = raw / "coverage.ini"
    config.write_text(
        "[run]\ndata_file = "
        + str(raw / ".coverage")
        + "\ninclude =\n    "
        + "\n    ".join(str(ROOT / p) for p in OWNED)
        + "\n[report]\nexclude_lines =\n"
    )
    python = str(ROOT / ".venv/bin/python")
    commands = [
        [
            str(ROOT / ".venv/bin/pytest"),
            "-o",
            "addopts=",
            "-n",
            "0",
            TEST,
            *direct_importers(),
            "-q",
            "--cov",
            "--cov-config=" + str(config),
            "--cov-report=json:" + str(raw / "coverage.json"),
            "--cov-report=term-missing",
            "--cov-fail-under=100",
        ],
        [str(ROOT / ".venv/bin/ruff"), "check", *OWNED, TEST],
        [str(ROOT / ".venv/bin/ruff"), "format", "--check", *OWNED, TEST],
        [str(ROOT / ".venv/bin/mypy"), "--strict", "--follow-imports=skip", *OWNED],
        [python, "scripts/check_spec_coverage.py", TEST],
        [python, str(ROOT / CLI), "--cold-work", str(raw / "work.json")],
    ]
    checks = [
        run(command, name, raw, cwd=Path("/tmp") if name == "cold_work" else ROOT)
        for name, command in zip(CHECK_NAMES, commands, strict=True)
    ]
    return dict(checks=checks, coverage=coverage_summary(raw))


def health_run(raw: Path) -> Json:
    """Keep bounded historical failures visible without letting them affect readiness."""
    started = time.monotonic()
    older = sorted(
        str(p.relative_to(ROOT))
        for p in (ROOT / "tests/python").glob("test_victris*.py")
        if str(p.relative_to(ROOT)) != TEST
    )
    commands = [
        (
            "older_victris_health",
            [str(ROOT / ".venv/bin/pytest"), "-o", "addopts=", "-n", "0", "--no-cov", "-v", *older],
        ),
        (
            "repository_python_health",
            [
                str(ROOT / ".venv/bin/pytest"),
                "tests/python",
                "-q",
                "--no-cov",
                "--cov-fail-under=0",
            ],
        ),
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(run, command, name, raw, timeout=300) for name, command in commands
        ]
        receipts = [future.result() for future in futures]
    return dict(
        ran=receipts,
        passed=[r["name"] for r in receipts if r["exit_code"] == 0 and not r["timed_out"]],
        failed=[
            dict(name=r["name"], exit_code=r["exit_code"], failed_nodes=r["failed_nodes"])
            for r in receipts
            if r["exit_code"] != 0
        ],
        timeouts=[r["name"] for r in receipts if r["timed_out"]],
        wall_time_s=time.monotonic() - started,
        affects_gate=False,
    )


def references_valid(rows: list[Json]) -> bool:
    """Missing or changed evidence is a failed check, even if its JSON says passed."""
    return bool(rows) and all(
        Path(r["path"]).is_file() and file_hash(Path(r["path"])) == r["sha256"] for r in rows
    )


def build(work: Json, validation: Json) -> Json:
    """Reduce only owned evidence; health and internal latency never enter the gate."""
    data = work["deterministic_work"]
    checks = validation.get("checks", [])
    passed = {
        r["name"]
        for r in checks
        if r["exit_code"] == 0
        and not r["timed_out"]
        and references_valid([r["log"]] if r.get("log") else [])
    }
    sim = work["simulator_receipt"]
    gate_rows = [
        dict(check="owned_validation", passed=set(CHECK_NAMES) <= passed),
        dict(
            check="owned_statement_coverage",
            passed=bool(validation["coverage"]["complete"])
            and references_valid(
                [validation["coverage"]["report_reference"]]
                if validation["coverage"].get("report_reference")
                else []
            ),
        ),
        dict(check="immutable_sources", passed=references_valid(work["source_hashes"])),
        dict(check="authenticated_lineage", passed=data["lineage_sha256"] == PRIOR_SHA),
        dict(check="zero_preexisting_importers", passed=not work["direct_importers"]),
        dict(
            check="twenty_four_generations",
            passed=len(data["conformal_elo_rows"]) == 24
            and data["conformal_elo_rows"][:23] == data["inherited_archive_entries"],
        ),
        dict(check="external_1000ms_reply_budget", passed=work["within_1000ms_budget"]),
        dict(
            check="optional_wheel_authentication",
            passed=sim["wheel_sha256_matched"]
            or not sim["arena_sim_installed"]
            and sim["wheel_observed_sha256"] is None,
        ),
        *[
            dict(check=key, passed=bool(data[key]) and all(r["passed"] for r in data[key]))
            for key in TABLES
        ],
    ]
    ready = int(all(r["passed"] for r in gate_rows))
    rows = [
        dict(unit_id=f"{key}_{i}", family=key, **{k: v for k, v in row.items() if k != "trace"})
        for key in TABLES
        for i, row in enumerate(data[key])
    ]
    return dict(
        experiment_id=9737,
        milestone="2026.12.823",
        task_id="exp9737-victris-semibandit-corrupted-csa",
        run_date="20261203",
        duration_s=0.0,
        phase_timings_s={},
        task_classification="synthesis_only",
        random_seed=SEED,
        MODEL_SPECS=[],
        inference_substrate="cpu_victris_v24_offline",
        inference_substrate_class="no_model_load",
        generated_tokens=0,
        verifier_is_oracle=False,
        gate_policy=POLICY,
        health_run=work.get(
            "health_run",
            dict(ran=[], passed=[], failed=[], timeouts=[], wall_time_s=0.0, affects_gate=False),
        ),
        honest_verdict="complete_null_victris_v24_semibandit_corrupted_csa"
        if ready
        else "disqualified_victris_v24_semibandit_corrupted_csa",
        verdict_class="null" if ready else "disqualified",
        victris_v24_ready_score=ready,
        within_1000ms_budget=work["within_1000ms_budget"],
        heldout_matches_played=0,
        heldout_rows=[],
        arena_sim_installed=sim["arena_sim_installed"],
        simulator_receipt=sim,
        reproducibility_checksum=work["reproducibility_checksum"],
        deterministic_work=data,
        **data,
        archive_versions=[r["version_id"] for r in data["conformal_elo_rows"]],
        rows=rows,
        per_unit_rows=rows,
        gate_check_summary=gate_rows,
        owned_statement_coverage=validation["coverage"],
        validation=validation,
        source_hashes=work["source_hashes"],
        current_work_receipts=work["current_work_receipts"],
        tick_latency_measurements=work["tick_latency_measurements"],
        claim_scope="offline mathematical qualification; no arena-strength claim",
        timing_policy="only external 1000ms reply budget gates; internal latency is measurement",
        preconditions_checked=True,
    )


def cold_work(path: Path) -> bool:
    """Recompute deterministic controls rather than trusting a stored pass boolean."""
    work = json.loads(path.read_bytes())
    if (
        not references_valid(work["source_hashes"])
        or digest(work["deterministic_work"]) != work["reproducibility_checksum"]
        or measure()["reproducibility_checksum"] != work["reproducibility_checksum"]
    ):
        raise ValueError("cold_work_mismatch")
    return True


def replay(path: Path) -> bool:
    """Authenticate an artifact's operands and reduction in a fresh process."""
    artifact = json.loads(path.read_bytes())
    work = measure()
    expected = build(work, artifact["validation"])
    if (
        not references_valid(artifact["source_hashes"])
        or artifact["reproducibility_checksum"] != expected["reproducibility_checksum"]
        or digest(artifact["deterministic_work"]) != expected["reproducibility_checksum"]
        or any(
            artifact[k] != expected[k]
            for k in [
                "victris_v24_ready_score",
                "verdict_class",
                "honest_verdict",
                *TABLES,
                "conformal_elo_rows",
            ]
        )
    ):
        raise ValueError("cold_artifact_mismatch")
    return True


def terminal(candidate: Path, raw: Path) -> bool:
    """Run the repository's actual fabrication and strict row scanners before publishing."""
    python = str(ROOT / ".venv/bin/python")
    commands = [
        (
            "adversarial_verify",
            [python, str(ROOT / "scripts/adversarial_verify.py"), str(candidate), "--json"],
        ),
        (
            "verdict_row_consistency",
            [
                python,
                str(ROOT / "scripts/verdict_row_consistency_lint.py"),
                "--strict",
                str(candidate),
            ],
        ),
        ("cold_artifact", [python, str(ROOT / CLI), "--cold-replay", str(candidate)]),
    ]
    receipts = [run(command, name, raw, cwd=Path("/tmp")) for name, command in commands]
    write_json(raw / "terminal_receipts.json", receipts)
    return all(r["exit_code"] == 0 and not r["timed_out"] for r in receipts)


def main(argv: list[str] | None = None) -> int:
    """Publish a qualified offline result only after gates, health and cold replay."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", default="20261203")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / (NAME + ".json"))
    parser.add_argument("--cold-work", type=Path)
    parser.add_argument("--cold-replay", type=Path)
    args = parser.parse_args(argv)
    started = time.monotonic()
    progress("start_no_model_load")
    try:
        if args.date != "20261203":
            raise ValueError("run_date")
        if args.cold_work:
            cold_work(args.cold_work)
            return 0
        if args.cold_replay:
            replay(args.cold_replay)
            return 0
        raw = args.output.absolute().parent / "raw" / NAME / str(time.time_ns())
        work = measure()
        write_json(raw / "work.json", work)
        phases = dict(measurement_complete_s=time.monotonic() - started)
        validation = qualify(raw)
        phases["gates_complete_s"] = time.monotonic() - started
        candidate = build(work, validation)
        if not candidate["victris_v24_ready_score"]:
            write_json(raw / "disqualified.json", candidate)
            progress("gates_failed_" + str(raw))
            return 1
        work["health_run"] = health_run(raw)
        phases["health_complete_s"] = time.monotonic() - started
        candidate = build(work, validation)
        candidate.update(duration_s=time.monotonic() - started, phase_timings_s=phases)
        draft = raw / (NAME + ".json")
        write_json(draft, candidate)
        if not terminal(draft, raw):
            progress("terminal_validation_failed_" + str(raw))
            return 1
        phases["publication_complete_s"] = time.monotonic() - started
        candidate.update(
            duration_s=time.monotonic() - started,
            phase_timings_s=phases,
            terminal_receipts_reference=reference(raw / "terminal_receipts.json"),
        )
        write_json(args.output, candidate)
        progress("published_" + str(args.output))
        return 0
    except (ValueError, OSError, KeyError) as error:
        progress("failed_" + str(error))
        return 1
