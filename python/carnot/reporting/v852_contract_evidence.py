"""REQ-V852-CONTRACT-1/RETENTION: bind V852 to immutable upstream evidence."""

import ast
from datetime import datetime, UTC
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
NAME = "experiment_10117_v852_contract"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v852_contract_10117.py"
CONFIG = "openspec/change-proposals/v852-contract-inputs.json"
DESIGN = "openspec/change-proposals/research-roadmap-vNEXT.md"
ACTIVE = "research-roadmap.yaml"
POLICY = "current_milestone_only_v1"
OWNED = [
    "python/carnot/reporting/v852_contract_evidence.py",
    "python/carnot/reporting/v852_contract.py",
    CLI,
]


def progress(phase: str) -> None:
    """Flush boundaries so operators can distinguish work from a stalled process."""
    print(f"[exp10117] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def resolve_pin(root: Path, name: str, pin: str) -> Json:
    """A later active milestone may replace names, but cannot replace V852 bytes."""
    patterns = {
        DESIGN: "research-roadmap-v852-preserved-*.md",
        ACTIVE: "research-roadmap-v852-queue-preserved-*.yaml",
    }
    candidates = [
        root / name,
        *([root / "research-roadmap-next.yaml"] if name == ACTIVE else []),
        *sorted((root / "openspec/change-proposals").glob(patterns.get(name, "__no_archive__"))),
    ]
    for path in candidates:
        if path.is_file() and sha256_file(path) == pin:
            return dict(path=str(path.absolute()), sha256=pin)
    raise ValueError("input_drift:" + name)


def authenticate_operand(reference: Json) -> Path:
    """Labels stay sealed even to hash readers; the authenticated producer binds their pin."""
    if Path(reference["path"]).name in {"evaluator_labels.json", "evaluator_vault.json"}:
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
    """Check declarations independently so matching replacement hashes cannot hide bad wiring."""
    embedded = text.split(b"```yaml\n", 1)[1].split(b"```", 1)[0]
    tasks = yaml.load(queue_bytes, Loader=yaml.CSafeLoader)["tasks"]
    positions = {task["id"]: i for i, task in enumerate(tasks)}
    rows = [
        check(
            "embedded_yaml_byte_parity",
            canonical_hash(embedded.decode()),
            canonical_hash(queue_bytes.decode()),
        ),
        check(
            "milestone",
            "2026.12.852",
            yaml.load(queue_bytes, Loader=yaml.CSafeLoader).get("milestone"),
        ),
        check("task_count", 14, len(tasks)),
        check("fourteen_task_ids", config["task_ids"], [t["id"] for t in tasks]),
        check(
            "experiment_numbers",
            list(range(10117, 10131)),
            [int(t["id"].split("-", 1)[0][3:]) for t in tasks],
        ),
        check("full_task_digest", config["task_hash"], canonical_hash(tasks)),
    ]
    table_rows = re.findall(
        r"^\| (\d+) \| (\d+) \| (exp[^ |]+) \| ([^ |]+) \|$", text.decode(), re.M
    )
    rows.append(
        check(
            "design_task_table",
            [[str(i + 1), str(t["phase"]), t["id"], t["deliverable"]] for i, t in enumerate(tasks)],
            [list(row) for row in table_rows],
        )
    )
    for i, task in enumerate(tasks):
        try:
            # The conductor preserves literal braces through its replacement fallback.
            prompt = task["prompt"]
            for literal in config["prompt_literals"]:
                prompt = re.sub(
                    r"(?<!\{)" + re.escape(literal) + r"(?!\})", "{" + literal + "}", prompt
                )
            prompt.format(project_root=str(ROOT), date="20261212")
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
        rows.append(check(task["id"] + ":milestone", "2026.12.852", task.get("milestone")))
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
        if 10122 <= int(task["id"].split("-", 1)[0][3:]) <= 10124:
            forbidden = {
                "slice_start",
                "slice_end",
                "shard_item_count",
                "raw_npy_pair_count",
                "requested_live_forwards",
                "live_forward_count",
            }
            prompt = task["prompt"]
            rule = "Nest planned slice/forward counts ONLY inside shard_spec"
            rows.append(
                check(
                    task["id"] + ":nested_shard_bounds",
                    True,
                    rule in prompt and not forbidden.intersection(task),
                )
            )
    return rows


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate retained evidence without executing historical tests or opening labels."""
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
    progress("roadmap_parity_before")
    text = authenticated(resolve_pin(root, DESIGN, config["pins"][DESIGN])).read_bytes()
    queue_bytes = authenticated(resolve_pin(root, ACTIVE, config["pins"][ACTIVE])).read_bytes()
    checks.extend(authority(text, queue_bytes, config))
    progress("roadmap_parity_after")
    prior = read(config["previous_config_reference"])
    sources.append(config["previous_config_reference"])
    checks.append(check("unaltered_v780_v850_lineage", prior["history"], config["history"][:-1]))
    checks.append(
        check(
            "isolated_generations",
            list(range(780, 852)),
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
    progress("retained_assets_authentication_before")
    valid: dict[int, bool] = {}
    assets = []
    audits = []
    for producer in [
        *config["authorities"],
        *config["sealed_audits"],
        *config["lineage_authorities"],
    ]:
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
            if Path(pin["path"]).name in {"evaluator_labels.json", "evaluator_vault.json"}:
                continue
            authenticate_operand(pin)
            copy = retain(
                pin, raw / "retained" / pin["sha256"].split(":")[1] / Path(pin["path"]).name
            )
            copies.append(copy)
            sources.extend([pin, copy])
        for operand in producer.get("operands", []):
            copy = retain(operand, raw / "retained" / str(number) / Path(operand["path"]).name)
            copies.append(copy)
            sources.extend([operand, copy])
        checks.extend(rows)
        valid[number] = bool(rows) and all(r["passed"] for r in rows)
        record = dict(experiment_id=number, reference=producer["reference"], sidecars=copies)
        if number in config["retained_asset_ids"]:
            assets.append(record)
        if producer in config["sealed_audits"]:
            audits.append(record)
        progress(f"exp{number}_authenticated")
    assets.sort(key=lambda asset: config["retained_asset_ids"].index(asset["experiment_id"]))
    progress("retained_assets_authentication_after")
    checks.append(check("twenty_two_direct_assets", 22, len(assets)))
    checks.append(
        check(
            "nineteen_sealed_audits",
            [
                9801,
                9814,
                9827,
                9840,
                9870,
                9883,
                9896,
                9909,
                9922,
                9935,
                9960,
                9989,
                10014,
                10028,
                10042,
                10071,
                10086,
                10100,
                10114,
            ],
            [a["experiment_id"] for a in audits],
        )
    )
    checks.append(
        check(
            "diagnostic_manifest",
            [
                9961,
                9966,
                9990,
                9996,
                9997,
                9998,
                10043,
                10045,
                10048,
                *range(10050, 10060),
                10072,
                10092,
                10101,
                10107,
            ],
            [r["experiment_id"] for r in config["diagnostic_only"]],
        )
    )
    checks.append(
        check(
            "diagnostic_cannot_gate",
            True,
            all(
                r["readiness_authority"] is False and r["experiment_id"] not in valid
                for r in config["diagnostic_only"]
            ),
        )
    )
    for diagnostic in config["diagnostic_only"]:
        if diagnostic["reference"] is None:
            pin = diagnostic["absence_reference"]
            capstone = read(pin)
            rows = [
                r
                for r in capstone["outcome_rows"]
                if r["experiment_id"] == diagnostic["experiment_id"]
            ]
            checks.append(
                check(
                    f"exp{diagnostic['experiment_id']}:absent_producer",
                    [[diagnostic["task_id"], "missing", None]],
                    [[r["task_id"], r["disposition"], r["reference"]["sha256"]] for r in rows],
                )
            )
        else:
            pin = diagnostic["reference"]
        authenticate_operand(pin)
        sources.append(pin)
    history_path = "python/carnot/reporting/historical_contract_inputs.py"
    unchanged = config["pins"][history_path] == sha256_file(root / history_path)
    checks.append(check("historical_contract_inputs_sha256_unmodified", True, unchanged))
    scores = {
        name: int(all(valid[n] for n in numbers))
        for name, numbers in config["score_assets"].items()
    }
    scores["replay_authority_ready_score"] = int(bool(checks) and all(r["passed"] for r in checks))
    sidecar = table(
        raw,
        "authority_tables",
        dict(
            checks=checks,
            historical_input_roots=historical,
            random_seed=10117,
            reproducibility_checksum=canonical_hash(checks),
        ),
    )
    tasks = yaml.load(queue_bytes, Loader=yaml.CSafeLoader)["tasks"]
    task_sidecar = table(raw, "full_task_objects", tasks)
    progress("authentication_after")
    return dict(
        random_seed=10117,
        reproducibility_checksum=canonical_hash(dict(config=config, checks=checks)),
        gate_policy=POLICY,
        inspection_root=str(root.absolute()),
        inspection_raw=str(raw.absolute()),
        checks=checks,
        sources=sources,
        authority_scores=scores,
        retained_assets=assets,
        sealed_nineteen_audit_references=audits,
        historical_contract_inputs_unmodified=unchanged,
        retained_references={
            f"retained_exp{a['experiment_id']}_reference": a["reference"]
            for a in [*assets, *config["authorities"], *config["lineage_authorities"], *audits]
        },
        tasks=tasks,
        compact_table_references=[sidecar, task_sidecar],
        diagnostic_only=config["diagnostic_only"],
        diagnostic_v850_references=config["diagnostic_only"][-3:-1],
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
