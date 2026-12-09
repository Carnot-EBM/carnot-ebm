"""REQ-REPORT-9993-AUTHORITY/RETENTION: bind V842 to immutable upstream evidence."""

import ast
from copy import deepcopy
import hashlib
import json
import time
from pathlib import Path
import re
import subprocess
from typing import Any

import yaml

from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.v830_contract_evidence import authenticated
from carnot.reporting.v830_contract_evidence import check
from carnot.reporting.v830_contract_evidence import read
from carnot.reporting.v830_contract_evidence import ref
from carnot.reporting.v830_contract_evidence import retain
from carnot.reporting.v830_contract_evidence import table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9993_v843_contract"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v843_contract_9993.py"
CONFIG = "openspec/change-proposals/v843-contract-inputs.json"
DESIGN = "openspec/change-proposals/research-roadmap-vNEXT.md"
ACTIVE = "research-roadmap.yaml"
POLICY = "current_milestone_only_v1"
OWNED = [
    "python/carnot/reporting/v843_contract_evidence.py",
    "python/carnot/reporting/v843_contract.py",
    CLI,
]
SCORE_ASSETS = {
    "v842_pad1024_runtime_retained_score": [9981],
    "v842_acl_heads_retained_score": [9987],
    "v842_lineage_retained_score": [*range(9979, 9990), 9991, 9992],
    "v826_runtime_retained_score": [9774],
    "v828_general_heads_retained_score": [9799],
    "v829_dialogue_heads_retained_score": [9812],
    "v830_qa_heads_retained_score": [9825],
    "v831_fever_heads_retained_score": [9838],
    "v833_prmbench_heads_retained_score": [9868],
    "v834_gsmplus_heads_retained_score": [9881],
    "v835_summ_heads_retained_score": [9894],
    "v836_readme_heads_retained_score": [9907],
    "v840_lineage_retained_score": [9964, 9963],
    "v841_lineage_retained_score": [9965, 9968, 9978],
    "v840_mmlupro_heads_retained_score": [9958],
    "v837_tool_heads_retained_score": [9920],
    "v838_nlifever_heads_retained_score": [9933],
    "source_ready_score": [9097, 9979],
    "static_methods_ready_score": [9126, 9979],
    "online_methods_ready_score": [9132, 9979],
}


def progress(phase: str) -> None:
    """Flush boundaries so operators can distinguish work from a stalled process."""
    print(f"[exp9993] phase={phase}", flush=True)


def resolve_pin(root: Path, name: str, pin: str) -> Json:
    """A later active milestone may replace names, but cannot replace V843 bytes."""
    patterns = {
        DESIGN: "research-roadmap-v843-preserved-*.md",
        ACTIVE: "research-roadmap-v843-queue-preserved-*.yaml",
    }
    candidates = [
        root / name,
        *sorted((root / "openspec/change-proposals").glob(patterns.get(name, "__no_archive__"))),
    ]
    for path in candidates:
        if path.is_file() and sha256_file(path) == pin:
            return dict(path=str(path.absolute()), sha256=pin)
    raise ValueError("input_drift:" + name)


def authenticate_operand(reference: Json) -> Path:
    """Labels stay sealed even to hash readers; the authenticated producer binds their pin."""
    if Path(reference["path"]).name == "evaluator_labels.json":
        raise ValueError("sealed_labels")
    return authenticated(reference)


def modified_modules(root: Path) -> list[str]:
    """Git compares tracked Python bytes with HEAD, including staged changes."""
    progress("git_diff_before")
    result = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--", "python", "scripts", "tests"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    progress("git_diff_after")
    return sorted(
        p for p in result.stdout.splitlines() if p.endswith(".py") and p not in [*OWNED, TEST]
    )


def authority(text: bytes, queue_bytes: bytes, config: Json) -> list[Json]:
    """Byte parity catches whitespace changes; complete objects and declarations bind gates."""
    embedded = text.split(b"```yaml\n", 1)[1].split(b"```", 1)[0]
    queue = yaml.safe_load(queue_bytes)
    tasks = queue["tasks"]
    positions = {task["id"]: i for i, task in enumerate(tasks)}
    rows = [check("embedded_yaml_byte_parity", embedded, queue_bytes)]
    # Hash the byte evidence in rows so a primary never duplicates the complete prompts.
    rows[0] = check(
        "embedded_yaml_byte_parity",
        canonical_hash(embedded.decode()),
        canonical_hash(queue_bytes.decode()),
    )
    rows.extend(
        [
            check("milestone", "2026.12.843", queue.get("milestone")),
            check("task_count", 13, len(tasks)),
            check("thirteen_task_ids", config["task_ids"], [t["id"] for t in tasks]),
            check(
                "experiment_numbers",
                list(range(9993, 10006)),
                [int(t["id"].split("-", 1)[0][3:]) for t in tasks],
            ),
            check("full_task_digest", config["task_hash"], canonical_hash(tasks)),
        ]
    )
    for i, task in enumerate(tasks):
        try:
            task["prompt"].format(project_root=str(ROOT), date="20261209")
            formatted = True
        except (KeyError, ValueError, IndexError, AttributeError):
            formatted = False
        rows.append(check(task["id"] + ":prompt_format", True, formatted))
        failures = task.get("prior_failures", [])
        compliant = bool(failures) and all(
            set(failure) == {"experiment_id", "verdict", "addressed_by", "retire_if_same_verdict"}
            and all(
                isinstance(failure.get(key), str) and bool(failure[key].strip())
                for key in ("experiment_id", "verdict", "addressed_by")
            )
            and type(failure.get("retire_if_same_verdict")) is bool
            for failure in failures
        )
        rows.append(check(task["id"] + ":prior_failures", True, compliant))
        for gate in task.get("gated_on", []):
            upstream = positions.get(gate["upstream"], len(tasks))
            declared = ""
            if upstream < i and "REQUIRED ARTIFACT FIELDS:" in tasks[upstream]["prompt"]:
                declared = (
                    tasks[upstream]["prompt"]
                    .split("REQUIRED ARTIFACT FIELDS:", 1)[-1]
                    .split("Run command:", 1)[0]
                )
            fields = re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", declared)
            rows.append(
                check(
                    task["id"] + ":" + gate["artifact_field"],
                    True,
                    upstream < i
                    and gate["artifact_field"] in fields
                    and set(gate) == {"upstream", "artifact_field", "op", "value"}
                    and gate["op"] == "=="
                    and type(gate["value"]) is int
                    and gate["value"] == 1,
                )
            )
    return rows


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate operands and retain private bytes without executing historical tests."""
    progress("authentication_before")
    config = load_manifest(ref(root / CONFIG), {})
    sources = [ref(root / name) for name in [CONFIG, *OWNED, TEST]]
    checks = [
        check("gate_policy", POLICY, config["gate_policy"]),
        check("shared_modules_unmodified", [], modified_modules(root)),
    ]
    for name, pin in config["pins"].items():
        reference = resolve_pin(root, name, pin)
        if name in {DESIGN, ACTIVE}:
            reference = retain(reference, raw / "authority" / name)
        sources.append(reference)
    text = authenticated(resolve_pin(root, DESIGN, config["pins"][DESIGN])).read_bytes()
    queue_bytes = authenticated(resolve_pin(root, ACTIVE, config["pins"][ACTIVE])).read_bytes()
    checks.extend(authority(text, queue_bytes, config))
    prior = read(config["previous_config_reference"])
    sources.append(config["previous_config_reference"])
    checks.append(check("unaltered_v780_v842_lineage", prior["history"], config["history"][:-1]))
    checks.append(
        check(
            "isolated_generations",
            list(range(780, 843)),
            [h["generation"] for h in config["history"]],
        )
    )
    tree = ast.parse((root / "python/carnot/reporting/historical_contract_inputs.py").read_text())
    capstones = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "CAPSTONES" for t in node.targets)
    )
    checks.append(
        check(
            "historical_ast_inventory",
            config["historical_capstones"],
            {str(k): list(v) for k, v in capstones.items()},
        )
    )
    historical = []
    for item in config["history"]:
        retained = [
            retain(pin, raw / "historical" / str(item["generation"]) / name)
            for name, pin in item["sources"].items()
        ]
        sources.extend(item["sources"].values())
        sources.extend(retained)
        historical.append(dict(generation=item["generation"], sources=retained))
        progress(f"historical_v{item['generation']}_authenticated")
    valid: dict[int, bool] = {}
    assets = []
    for producer in config["authorities"]:
        number = producer["experiment_id"]
        value = read(producer["reference"])
        sources.append(producer["reference"])
        rows = [
            check(f"exp{number}:{key}", expected, value.get(key))
            for key, expected in producer["expected"].items()
        ]
        if number in (9774, 9981):
            pad = 512 if number == 9774 else 1024
            runtime = value.get(f"qualified_runtime_config_pad{pad}", {})
            rows.extend(
                [
                    check("runtime_pad_length", pad, runtime.get("pad_length")),
                    check("runtime_gpu", 1, runtime.get("cuda_device_index")),
                ]
            )
        copies = [
            retain(
                producer["reference"],
                raw / "retained" / str(number) / Path(producer["reference"]["path"]).name,
            )
        ]
        sources.extend(copies)
        for original in producer["references"]:
            pin = {k: v for k, v in original.items() if k != "field"}
            rows.append(
                check(f"exp{number}:" + original["field"], pin, value.get(original["field"]))
            )
            if Path(pin["path"]).name == "evaluator_labels.json":
                continue
            authenticate_operand(pin)
            copy = retain(
                pin, raw / "retained" / pin["sha256"].split(":")[1] / Path(pin["path"]).name
            )
            copies.append(copy)
            sources.extend([pin, copy])
        checks.extend(rows)
        valid[number] = bool(rows) and all(r["passed"] for r in rows)
        if number in config["retained_asset_ids"]:
            assets.append(
                dict(experiment_id=number, reference=producer["reference"], sidecars=copies)
            )
    assets.sort(key=lambda asset: config["retained_asset_ids"].index(asset["experiment_id"]))
    for reference in config["v840"].values():
        authenticate_operand(reference)
        sources.append(reference)
    prior_design = authenticated(config["v840"]["design_reference"]).read_bytes()
    prior_queue = authenticated(config["v840"]["queue_reference"]).read_bytes()
    prior_embedded = (
        prior_design.split(b"## Full machine-readable contract", 1)[1]
        .split(b"```yaml\n", 1)[1]
        .split(b"```", 1)[0]
    )
    checks.append(
        check(
            "preserved_v840_yaml_byte_parity",
            canonical_hash(prior_embedded.decode()),
            canonical_hash(prior_queue.decode()),
        )
    )
    capstone = read(config["v840"]["capstone_reference"])
    boundary = capstone["continuation_decisions"]["mmlupro_cohort_and_shards"]
    checks.append(check("v840_cohort_boundary", "passed", boundary.get("disposition")))
    outcomes = capstone["outcome_rows"]
    checks.extend(
        [
            check(
                "v840_all_thirteen_outcomes",
                list(range(9952, 9965)),
                [r["experiment_id"] for r in outcomes],
            ),
            check("v840_identities", True, all(r["identity_issues"] == [] for r in outcomes)),
            check(
                "mmlupro_heads_capstone_passed",
                "passed",
                next(r for r in outcomes if r["experiment_id"] == 9958)["disposition"],
            ),
            check(
                "fourteen_direct_assets",
                [
                    9981,
                    9774,
                    9987,
                    9958,
                    9933,
                    9920,
                    9907,
                    9894,
                    9881,
                    9868,
                    9838,
                    9825,
                    9812,
                    9799,
                ],
                [a["experiment_id"] for a in assets],
            ),
            check(
                "diagnostic_manifest",
                [9961, 9966, 9990],
                [r["experiment_id"] for r in config["diagnostic_only"]],
            ),
            check(
                "diagnostic_cannot_gate",
                True,
                all(r["readiness_authority"] is False for r in config["diagnostic_only"]),
            ),
            check(
                "diagnostic_no_readiness_authority",
                False,
                any(n in valid for n in (9961, 9966, 9990)),
            ),
        ]
    )
    for reference in config["v841"].values():
        authenticate_operand(reference)
        sources.append(reference)
    prior_design = authenticated(config["v841"]["design_reference"]).read_bytes()
    prior_queue = authenticated(config["v841"]["queue_reference"]).read_bytes()
    prior_embedded = prior_design.split(b"```yaml\n", 1)[1].split(b"```", 1)[0]
    checks.append(
        check(
            "preserved_v841_yaml_byte_parity",
            canonical_hash(prior_embedded.decode()),
            canonical_hash(prior_queue.decode()),
        )
    )
    outcomes = [*outcomes, *read(config["v841"]["capstone_reference"])["outcome_rows"]]
    checks.append(
        check(
            "v841_completed_experiments",
            4,
            read(config["v841"]["retro_reference"]).get("experiments_completed"),
        )
    )
    for reference in config["v842"].values():
        authenticate_operand(reference)
        sources.append(reference)
    prior_design = authenticated(config["v842"]["design_reference"]).read_bytes()
    prior_queue = authenticated(config["v842"]["queue_reference"]).read_bytes()
    checks.append(
        check(
            "preserved_v842_yaml_byte_parity",
            prior_queue,
            prior_design.split(b"```yaml\n", 1)[1].split(b"```", 1)[0],
        )
    )
    checks[-1] = check(
        "preserved_v842_yaml_byte_parity",
        canonical_hash(prior_queue.decode()),
        canonical_hash(prior_design.split(b"```yaml\n", 1)[1].split(b"```", 1)[0].decode()),
    )
    outcomes.extend(read(config["v842"]["capstone_reference"])["outcome_rows"])
    checks.append(
        check(
            "v842_completed_experiments",
            14,
            read(config["v842"]["retro_reference"]).get("experiments_completed"),
        )
    )
    checks.append(
        check(
            "v842_passed_lineage_ids", [*range(9979, 9990), 9991, 9992], config["v842_lineage_ids"]
        )
    )
    diagnostic_summary = []
    for diagnostic_pin in config["diagnostic_only"]:
        value = read(diagnostic_pin["reference"])
        sources.append(diagnostic_pin["reference"])
        number = diagnostic_pin["experiment_id"]
        outcome = next(row for row in outcomes if row["experiment_id"] == number)
        checks.append(
            check(
                f"exp{number}:diagnostic_verdict",
                diagnostic_pin["expected_verdict"],
                value.get("verdict_class"),
            )
        )
        checks.append(
            check(
                f"exp{number}:capstone_disposition",
                diagnostic_pin["expected_verdict"],
                outcome["disposition"],
            )
        )
        diagnostic_summary.append(
            dict(
                experiment_id=number,
                disposition=value["verdict_class"],
                readiness_authority=False,
                reason=diagnostic_pin["reason"],
                reference=diagnostic_pin["reference"],
            )
        )
    retro = read(config["v840"]["retro_reference"])
    checks.append(check("v840_completed_experiments", 13, retro.get("experiments_completed")))
    scores = {name: int(all(valid[n] for n in numbers)) for name, numbers in SCORE_ASSETS.items()}
    scores["replay_authority_ready_score"] = int(
        valid[9979] and bool(checks) and all(r["passed"] for r in checks)
    )
    history_path = "python/carnot/reporting/historical_contract_inputs.py"
    unchanged = config["pins"][history_path] == sha256_file(root / history_path)
    checks.append(check("historical_contract_inputs_sha256_unmodified", True, unchanged))
    sidecar = table(
        raw,
        "authority_tables",
        dict(
            checks=checks,
            historical_input_roots=historical,
            random_seed=9993,
            reproducibility_checksum=canonical_hash(checks),
        ),
    )
    progress("authentication_after")
    return dict(
        random_seed=9993,
        reproducibility_checksum=canonical_hash(dict(config=config, checks=checks)),
        gate_policy=POLICY,
        inspection_root=str(root.absolute()),
        inspection_raw=str(raw.absolute()),
        checks=checks,
        sources=sources,
        authority_scores=scores,
        retained_assets=assets,
        historical_contract_inputs_unmodified=unchanged,
        retained_references={
            "preserved_v840_reference": config["v840"]["capstone_reference"],
            "preserved_v840_design_reference": config["v840"]["design_reference"],
            "preserved_v840_queue_reference": config["v840"]["queue_reference"],
            **{f"preserved_v841_{k}": v for k, v in config["v841"].items()},
            **{f"preserved_v842_{k}": v for k, v in config["v842"].items()},
            **{f"retained_exp{a['experiment_id']}_reference": a["reference"] for a in assets},
        },
        tasks=[
            dict(id=t["id"], deliverable=t["deliverable"])
            for t in yaml.safe_load(queue_bytes)["tasks"]
        ],
        compact_table_references=[sidecar],
        diagnostic_only=config["diagnostic_only"],
        diagnostic_v840_exp9961_summary=diagnostic_summary,
        label_access_count=0,
    )


def load_manifest(reference: Json, cache: dict[str, Json] | None = None) -> Json:
    """Rehash current bytes on each call so cached parsing cannot conceal content drift."""
    data = Path(reference["path"]).read_bytes()
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    if digest != reference["sha256"]:
        raise ValueError("input_drift:" + reference["path"])
    if cache is None:
        value: Json = json.loads(data)
        return value
    if digest not in cache:
        cache.clear()
        cache[digest] = json.loads(data)
    return deepcopy(cache[digest])


def profile_manifest(reference: Json, repetitions: int = 3) -> Json:
    """Measure repeated parsing with identical authentication and defensive copies."""
    progress("manifest_profile_before")
    cache: dict[str, Json] = {}
    expected = load_manifest(reference, cache)
    measurements = {}
    equal = True
    for route in ("uncached", "cached"):
        progress("manifest_profile_" + route + "_before")
        started = time.monotonic()
        for _ in range(repetitions):
            observed = load_manifest(reference, cache if route == "cached" else None)
            equal = equal and observed == expected
        measurements[route] = time.monotonic() - started
        progress("manifest_profile_" + route + "_after")
    progress("manifest_profile_after")
    return dict(
        affects_gate=False,
        manifest_reference=reference,
        repetitions=repetitions,
        measurements_s=measurements,
        parsed_values_equal=equal,
        authentication="SHA256 of complete bytes per call",
        cache_policy="one content digest; defensive copy; warm cache",
    )
