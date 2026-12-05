"""REQ-REPORT-9822-AUTHORITY: preserve bytes so later queues cannot rewrite lineage."""

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import yaml

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9822_v830_contract"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v830_contract_9822.py"
CONFIG = "openspec/change-proposals/v830-contract-inputs.json"
DESIGN = "openspec/change-proposals/research-roadmap-vNEXT.md"
ACTIVE = "research-roadmap.yaml"
POLICY = "current_milestone_only_v1"
MAX_BYTES = 10_485_760
OWNED = [
    "python/carnot/reporting/v830_contract_evidence.py",
    "python/carnot/reporting/v830_contract.py",
    CLI,
]


def progress(phase: str) -> None:
    """Flushed boundaries keep long authentication and subprocess work observable."""
    print(f"[exp9822] phase={phase}", flush=True)


def ref(path: Path) -> Json:
    """Absolute paths let cold consumers run outside the checkout."""
    return dict(path=str(path.absolute()), sha256=sha256_file(path))


def authenticated(reference: Json) -> Path:
    """A missing file and a changed hash both invalidate the original authority."""
    path = Path(reference["path"])
    if not path.is_file() or sha256_file(path) != reference["sha256"]:
        raise ValueError("input_drift:" + str(path))
    return path


def read(reference: Json) -> Any:
    """Authenticate complete bytes before decoding any authority or sidecar."""
    return json.loads(authenticated(reference).read_bytes())


def resolve_pin(root: Path, name: str, pin: str) -> Json:
    """Rollover may move current names, but it cannot change the authority bytes."""
    candidates = [root / name]
    archive = {
        DESIGN: "research-roadmap-v830-preserved-*.md",
        ACTIVE: "research-roadmap-v830-queue-preserved-*.yaml",
    }
    if name in archive:
        candidates.extend(sorted((root / "openspec/change-proposals").glob(archive[name])))
    for path in candidates:
        if path.is_file() and sha256_file(path) == pin:
            return dict(path=str(path.absolute()), sha256=pin)
    raise ValueError("input_drift:" + name)


def retain(reference: Json, target: Path) -> Json:
    """Independent private copies stop replay mutations from changing historical bytes."""
    source = authenticated(reference)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    result = dict(path=str(target.absolute()), sha256=reference["sha256"])
    authenticated(result)
    return result


def table(raw: Path, name: str, payload: Any) -> Json:
    """Keep full tables in immutable sidecars and only their hashes in the primary."""
    path = raw / (name + ".json")
    if path.exists():
        if json.loads(path.read_bytes()) != payload:
            raise ValueError("sidecar_drift:" + name)
    else:
        atomic_json(path, payload)
    return ref(path)


def check(name: str, expected: Any, observed: Any) -> Json:
    """Strict types keep missing, false and measured zero separate."""
    return dict(
        name=name,
        expected=expected,
        observed=observed,
        passed=type(expected) is type(observed) and expected == observed,
    )


def modified_modules(root: Path) -> list[str]:
    """Inspect shared edits and owned additions without gating later tasks' new modules."""
    paths: list[str] = []
    for command in [
        [
            "git",
            "diff",
            "--name-only",
            "--no-renames",
            "--diff-filter=a",
            "HEAD",
            "--",
            "python/carnot",
            "scripts/experiments",
        ],
        ["git", "diff", "--name-only", "HEAD", "--", *OWNED],
        ["git", "ls-files", "--others", "--exclude-standard", "--", *OWNED],
    ]:
        progress("git_inventory_before")
        result = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
        progress("git_inventory_after")
        paths.extend(p for p in result.stdout.splitlines() if p.endswith(".py"))
    return sorted(set(paths))


def authority(text: str, queue: Json, config: Json) -> list[Json]:
    """Full-object comparison detects prompt or gate edits that ID-only checks miss."""
    section = text.split("## Full machine-readable contract", 1)[1]
    machine = yaml.safe_load(section.split("```yaml", 1)[1].split("```", 1)[0])
    tasks = queue["tasks"]
    rows = [
        [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        for line in text.split("## Task contract", 1)[1]
        .split("## Planning verification", 1)[0]
        .splitlines()
        if line.startswith("| ") and line.split("|")[1].strip().isdigit()
    ]
    expected = [
        [str(i), str(t["phase"]), t["id"], t["deliverable"]] for i, t in enumerate(tasks, 1)
    ]
    return [
        check("complete_ordered_contract", machine, queue),
        check("milestone", "2026.12.830", queue.get("milestone")),
        check("thirteen_task_ids", config["task_ids"], [t["id"] for t in tasks]),
        check("full_task_digest", config["task_hash"], canonical_hash(tasks)),
        check("task_count", 13, len(tasks)),
        check("human_table", expected, rows),
    ]


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate current authority and private historical roots without old test gates."""
    from carnot.reporting import historical_contract_inputs as history

    progress("authenticate_before")
    config = json.loads((root / CONFIG).read_bytes())
    checks = [check("gate_policy", POLICY, config["gate_policy"])]
    modified = modified_modules(root)
    checks.append(
        check("forbidden_shared_module_changes", [], [p for p in modified if p not in OWNED])
    )
    sources = [ref(root / CONFIG), ref(Path(history.__file__))]
    sources.extend(ref(root / name) for name in [*OWNED, TEST])
    for name, pin in config["pins"].items():
        reference = resolve_pin(root, name, pin)
        if name in {DESIGN, ACTIVE}:
            reference = retain(reference, raw / "current_authority" / name)
        sources.append(reference)
    queue = yaml.safe_load(
        authenticated(resolve_pin(root, ACTIVE, config["pins"][ACTIVE])).read_bytes()
    )
    text = authenticated(resolve_pin(root, DESIGN, config["pins"][DESIGN])).read_text()
    checks.extend(authority(text, queue, config))
    scores: Json = {}
    shard_retention = []
    retained_validation = []
    for producer in config["authorities"]:
        reference = producer["reference"]
        value = read(reference)
        sources.append(reference)
        number = producer["experiment_id"]
        producer_checks = [
            check(f"exp{number}:{key}", expected, value.get(key))
            for key, expected in producer["expected"].items()
        ]
        checks.extend(producer_checks)
        for original in producer["references"]:
            sources.append(original)
            if "field" in original and number in {
                9097,
                9126,
                9132,
                9763,
                9774,
                9777,
                9778,
                9786,
                9799,
                9804,
                9805,
                9806,
                9807,
                9812,
                9817,
                9818,
                9819,
                9820,
            }:
                binding = check(
                    f"exp{number}:" + original["field"],
                    {key: val for key, val in original.items() if key != "field"},
                    value.get(original["field"]),
                )
                producer_checks.append(binding)
                checks.append(binding)
            retained = retain(
                original,
                raw / "retained" / original["sha256"].split(":")[1] / Path(original["path"]).name,
            )
            sources.append(retained)
        score_name = {
            9097: "source_ready_score",
            9126: "static_methods_ready_score",
            9132: "online_methods_ready_score",
            9687: "v819_parity_retained_score",
            9774: "v826_runtime_retained_score",
            9799: "v828_general_heads_retained_score",
            9804: "v828_dialogue_cohort_retained_score",
            9812: "v829_dialogue_heads_retained_score",
            9817: "v829_qa_cohort_retained_score",
        }.get(number)
        if score_name:
            scores[score_name] = int(all(r["passed"] for r in producer_checks))
        if number in {9777, 9778, 9786}:
            shard_retention.append(all(r["passed"] for r in producer_checks))
        if number in {9633, 9634, 9635}:
            retained_validation.append(all(r["passed"] for r in producer_checks))
        if number == 9763:
            scores["v825_cohort_retained_score"] = int(all(r["passed"] for r in producer_checks))
    roots = []
    for item in config["history"]:
        generation = item["generation"]
        folder = raw / "historical" / f"v{generation}"
        copies = [retain(reference, folder / name) for name, reference in item["sources"].items()]
        sources.extend(item["sources"].values())
        sources.extend(copies)
        roots.append(
            dict(
                generation=generation,
                root=str(folder.absolute()),
                sources=copies,
                scope="preserved_execution_authority",
            )
        )
        progress(f"historical_v{generation}_authenticated")
    capstone = next(p for p in config["authorities"] if p["experiment_id"] == 9646)
    checks.append(
        check(
            "existing_v815_loader_registration",
            [Path(capstone["reference"]["path"]).name, capstone["reference"]["sha256"]],
            list(history.CAPSTONES[815]),
        )
    )
    checks.append(
        check("isolated_generations", list(range(780, 830)), [r["generation"] for r in roots])
    )
    preserved = {
        key: value for key, value in config.items() if key in {f"v{i}" for i in range(817, 830)}
    }
    for generation, item in preserved.items():
        retro = read(item["retro_reference"])
        sources.append(item["retro_reference"])
        checks.append(
            check(
                generation + "_completed_experiments",
                item["experiments_completed"],
                retro.get("experiments_completed"),
            )
        )
    for generation, numbers in [
        (822, list(range(9723, 9735))),
        (823, [9735, 9736, 9737, 9738, 9739, 9740, 9745, 9746]),
        (824, list(range(9747, 9760))),
        (825, [9760, 9761, 9762, 9763, 9772]),
        (826, [9773, 9774, 9775, 9776, 9777, 9778, 9779, 9784]),
        (827, [9785, 9786, 9787, 9788, 9794, 9795]),
        (828, list(range(9796, 9809))),
        (829, list(range(9809, 9822))),
    ]:
        checks.append(
            check(
                f"v{generation}_receipt_ids",
                numbers,
                [
                    p["experiment_id"]
                    for p in config["authorities"]
                    if p["experiment_id"] in numbers
                ],
            )
        )
        lineage = [r for r in checks if r["name"].startswith(tuple(f"exp{i}:" for i in numbers))]
        retro_check = next(r for r in checks if r["name"] == f"v{generation}_completed_experiments")
        scores[f"v{generation}_lineage_retained_score"] = int(
            bool(lineage)
            and all(r["passed"] for r in lineage)
            and checks[-1]["passed"]
            and retro_check["passed"]
        )
    cohort_pins = config["cohort"]
    for reference in cohort_pins.values():
        authenticated(reference)
        sources.append(reference)
    audits = label_opening_audits(root)
    cohort_checks = [
        check(
            "cohort_pin_names",
            [
                "authority",
                "evaluator_labels.json",
                "public_roster.json",
                "seal.json",
                "shard_a.json",
                "shard_b.json",
                "shard_c.json",
            ],
            sorted(cohort_pins),
        ),
        check("unopened_test300_label_audits", [], audits),
    ]
    checks.extend(cohort_checks)
    scores["v825_cohort_retained_score"] *= int(all(r["passed"] for r in cohort_checks))
    scores["v827_all_general_shards_retained_score"] = int(shard_retention == [True] * 3)
    dialogue_pins = config["dialogue_cohort"]
    for reference in dialogue_pins.values():
        authenticated(reference)
        sources.append(reference)
    dialogue_check = check("dialogue_cohort_pin_names", sorted(cohort_pins), sorted(dialogue_pins))
    checks.append(dialogue_check)
    scores["v828_dialogue_cohort_retained_score"] *= int(dialogue_check["passed"])
    dialogue_rows = [
        row
        for row in checks
        if row["name"].startswith(tuple(f"exp{number}:" for number in [9805, 9806, 9807]))
    ]
    scores["v828_all_dialogue_shards_retained_score"] = int(
        bool(dialogue_rows) and all(row["passed"] for row in dialogue_rows)
    )
    qa_pins = config["qa_cohort"]
    for reference in qa_pins.values():
        authenticated(reference)
        sources.append(reference)
    qa_check = check("qa_cohort_pin_names", sorted(cohort_pins), sorted(qa_pins))
    checks.append(qa_check)
    scores["v829_qa_cohort_retained_score"] *= int(qa_check["passed"])
    qa_rows = [
        row
        for row in checks
        if row["name"].startswith(tuple(f"exp{number}:" for number in [9818, 9819, 9820]))
    ]
    scores["v829_all_qa_shards_retained_score"] = int(
        bool(qa_rows) and all(row["passed"] for row in qa_rows)
    )
    scores["v815_validation_retained_score"] = int(retained_validation == [True] * 3)
    scores["replay_authority_ready_score"] = int(all(r["passed"] for r in checks))
    sidecar = table(
        raw,
        "authority_tables",
        dict(tasks=queue["tasks"], sources=sources, historical_input_roots=roots, checks=checks),
    )
    progress("authenticate_after")
    return dict(
        gate_policy=POLICY,
        inspection_root=str(root.absolute()),
        inspection_raw=str(raw.absolute()),
        checks=checks,
        tasks=[dict(id=t["id"], deliverable=t["deliverable"]) for t in queue["tasks"]],
        sources=sources,
        historical_input_roots=roots,
        modified_python_modules=modified,
        **{"preserved_" + key: value for key, value in preserved.items()},
        authority_scores=scores,
        compact_table_references=[sidecar],
        historical_contract_inputs_unmodified=(
            config["pins"]["python/carnot/reporting/historical_contract_inputs.py"]
            == ref(Path(history.__file__))["sha256"]
        ),
        retained_references=dict(
            preserved_v829_reference=preserved["v829"]["design_reference"],
            preserved_v828_reference=preserved["v828"]["design_reference"],
            preserved_v827_reference=preserved["v827"]["design_reference"],
            **{
                f"retained_exp{number}_reference": next(
                    p["reference"] for p in config["authorities"] if p["experiment_id"] == number
                )
                for number in [
                    9763,
                    9774,
                    9786,
                    9777,
                    9778,
                    9799,
                    9804,
                    9805,
                    9806,
                    9807,
                    9812,
                    9817,
                    9818,
                    9819,
                    9820,
                ]
            },
        ),
    )


def label_opening_audits(root: Path) -> list[str]:
    """Inventory audit paths without opening evaluator files or inspecting label values."""
    audits = []
    results = root / "results"
    for number in [*range(9764, 9771), *range(9780, 9783), *range(9789, 9794)]:
        for directory in (results / "raw").glob(f"experiment_{number}*"):
            for path in directory.rglob("*"):
                name = path.name.lower()
                if (
                    path.is_file()
                    and "audit" in name
                    and any(token in name for token in ("label", "evaluator", "test300", "holdout"))
                ):
                    audits.append(str(path.relative_to(root)))
        for path in results.glob(f"experiment_{number}*audit*.json"):
            audits.append(str(path.relative_to(root)))
    return sorted(set(audits))
