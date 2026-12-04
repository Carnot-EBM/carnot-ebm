"""REQ-REPORT-9723-AUTHORITY: preserve bytes so later queues cannot rewrite lineage."""

import json
from pathlib import Path
import shutil
import subprocess
from typing import Any

import yaml

from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_9723_v822_contract"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v822_contract_9723.py"
CONFIG = "openspec/change-proposals/v822-contract-inputs.json"
DESIGN = "openspec/change-proposals/research-roadmap-v822-preserved-20261202.md"
ACTIVE = "openspec/change-proposals/research-roadmap-v822-queue-preserved-20261202.yaml"
ORIGINAL_CONTRACTS = {
    "openspec/change-proposals/research-roadmap-vNEXT.md": DESIGN,
    "research-roadmap.yaml": ACTIVE,
}
POLICY = "current_milestone_only_v1"
MAX_BYTES = 10_485_760
OWNED = [
    "python/carnot/reporting/v822_contract_evidence.py",
    "python/carnot/reporting/v822_contract.py",
    CLI,
]


def progress(phase: str) -> None:
    """Flushed boundaries keep long authentication and subprocess work observable."""
    print(f"[exp9723] phase={phase}", flush=True)


def ref(path: Path) -> Json:
    """Absolute paths let cold consumers run outside the checkout."""
    return dict(path=str(path.absolute()), sha256=sha256_file(path))


def authenticated(reference: Json) -> Path:
    """A missing file and a changed hash both invalidate the original authority."""
    path = Path(reference["path"])
    for original, preserved in ORIGINAL_CONTRACTS.items():
        if path == ROOT / original:
            path = ROOT / preserved
    if not path.is_file() or sha256_file(path) != reference["sha256"]:
        raise ValueError("input_drift:" + str(path))
    return path


def read(reference: Json) -> Any:
    """Authenticate complete bytes before decoding any authority or sidecar."""
    value = json.loads(authenticated(reference).read_bytes())
    if Path(reference["path"]) == ROOT / "openspec/change-proposals/v822-capstone-inputs.json":
        for original, preserved in ORIGINAL_CONTRACTS.items():
            value["contracts"][preserved] = value["contracts"][original]
    return value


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
        result = subprocess.run(command, cwd=root, check=True, capture_output=True, text=True)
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
        check("milestone", "2026.12.822", queue.get("milestone")),
        check("twelve_task_ids", config["task_ids"], [t["id"] for t in tasks]),
        check("full_task_digest", config["task_hash"], canonical_hash(tasks)),
        check("task_count", 12, len(tasks)),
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
        reference = dict(path=str(root / name), sha256=pin)
        authenticated(reference)
        sources.append(reference)
    queue = yaml.safe_load((root / ACTIVE).read_bytes())
    checks.extend(authority((root / DESIGN).read_text(), queue, config))
    scores: Json = {}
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
        }.get(number)
        if score_name:
            scores[score_name] = int(all(r["passed"] for r in producer_checks))
        if number in {9633, 9634, 9635}:
            retained_validation.append(all(r["passed"] for r in producer_checks))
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
        check("isolated_generations", list(range(780, 822)), [r["generation"] for r in roots])
    )
    preserved = config["v817"]
    retro = read(preserved["retro_reference"])
    sources.append(preserved["retro_reference"])
    checks.append(check("v817_completed_experiments", 4, retro.get("experiments_completed")))
    diagnosis = read(
        next(p["reference"] for p in config["authorities"] if p["experiment_id"] == 9661)
    )
    rows = diagnosis["per_unit_rows"]
    expected = preserved["diagnosis"]
    observed = dict(
        comparison_count=len(rows),
        geometry_conditions=diagnosis["ablation_summary"]["geometry_conditions"],
        repeat_count=sum(r["kind"] == "repeat" for r in rows),
        cross_prompt_count=sum(r["kind"] == "cross_prompt" for r in rows),
        control_max_abs_error=max(
            r["max_abs_logit_error"] for r in rows if r["kind"] in {"repeat", "cross_prompt"}
        ),
        cpu_chunk_spill_delta=diagnosis["cpu_reference_summary"]["cpu_chunk_parity"][0][
            "max_abs_delta_spill"
        ],
    )
    checks.extend(check("v817:" + key, value, observed[key]) for key, value in expected.items())
    preserved_v818 = config["v818"]
    retro_v818 = read(preserved_v818["retro_reference"])
    sources.append(preserved_v818["retro_reference"])
    checks.append(check("v818_completed_experiments", 4, retro_v818.get("experiments_completed")))
    single = read(next(p["reference"] for p in config["authorities"] if p["experiment_id"] == 9674))
    cpu = [r for r in single["cpu_reference_summary"] if r["kernel_mode"] == "cuda_default"]
    controls = [
        r
        for r in single["per_unit_rows"]
        if r["kernel_mode"] == "cuda_default" and r["kind"] in {"repeat", "cross_prompt"}
    ]
    observed_v818 = dict(
        cpu_top1=[r["top1_token_agreement_rate"] for r in cpu],
        cpu_mean_abs_delta_nll=[r["mean_abs_delta_nll"] for r in cpu],
        cpu_correlations=[r["correlations"] for r in cpu],
        control_count=len(controls),
        control_max_abs_error=max(r["max_abs_logit_error"] for r in controls),
        vram={k: v for k, v in single["vram_envelope_summary"].items() if k != "logits"},
    )
    checks.extend(
        check("v818:" + key, expected, observed_v818[key])
        for key, expected in preserved_v818["single_pass"].items()
    )
    preserved_v819 = config["v819"]
    retro_v819 = read(preserved_v819["retro_reference"])
    sources.append(preserved_v819["retro_reference"])
    checks.append(check("v819_completed_experiments", 5, retro_v819.get("experiments_completed")))
    preserved_v820 = config["v820"]
    retro_v820 = read(preserved_v820["retro_reference"])
    sources.append(preserved_v820["retro_reference"])
    checks.append(check("v820_completed_experiments", 4, retro_v820.get("experiments_completed")))
    preserved_v821 = config["v821"]
    retro_v821 = read(preserved_v821["retro_reference"])
    sources.append(preserved_v821["retro_reference"])
    checks.append(check("v821_completed_experiments", 4, retro_v821.get("experiments_completed")))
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
        preserved_v817=preserved,
        preserved_v818=preserved_v818,
        preserved_v819=preserved_v819,
        preserved_v820=preserved_v820,
        preserved_v821=preserved_v821,
        authority_scores=scores,
        compact_table_references=[sidecar],
    )
