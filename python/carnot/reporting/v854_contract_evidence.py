"""REQ-V854-CONTRACT-1: bind the contract to pinned evidence without reading labels."""

from datetime import UTC, datetime
from pathlib import Path
from string import Formatter
import re
from typing import Any

import yaml

from carnot.reporting.current_work_receipt import canonical_hash, sha256_file
from carnot.reporting.v830_contract_evidence import authenticated, check, read, ref, retain, table

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME = "experiment_10143_v854_contract"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_v854_contract_10143.py"
SPEC = "openspec/capabilities/v854-contract-10143/spec.md"
CONFIG = "openspec/change-proposals/v854-contract-inputs.json"
DESIGN = "openspec/change-proposals/research-roadmap-vNEXT.md"
ACTIVE = "research-roadmap.yaml"
POLICY = "current_milestone_only_v1"
OWNED = [
    "python/carnot/reporting/v854_contract_evidence.py",
    "python/carnot/reporting/v854_contract.py",
    CLI,
]


def progress(phase: str) -> None:
    """Print each boundary with its UTC clock."""
    print(f"[exp10143] phase={phase} utc={datetime.now(UTC).isoformat()}", flush=True)


def authenticate_operand(reference: Json) -> Path:
    """Keep evaluator labels sealed, including against hash readers."""
    if Path(reference["path"]).name in {"evaluator_labels.json", "evaluator_vault.json"}:
        raise ValueError("sealed_labels")
    return authenticated(reference)


def authority(text: bytes, queue_bytes: bytes, config: Json) -> list[Json]:
    """Check exact bytes, whole tasks, and independent gate declarations."""
    queue = yaml.load(queue_bytes, Loader=yaml.CSafeLoader)
    tasks = queue["tasks"]
    positions = {t["id"]: i for i, t in enumerate(tasks)}
    rows = [
        check(
            "embedded_yaml_byte_parity",
            text.split(b"```yaml\n", 1)[1].split(b"```", 1)[0],
            queue_bytes,
        ),
        check("milestone", "2026.12.854", queue.get("milestone")),
        check("task_count", 12, len(tasks)),
        check("task_ids", config["task_ids"], [t["id"] for t in tasks]),
        check(
            "experiment_numbers",
            list(range(10143, 10155)),
            [int(t["id"].split("-", 1)[0][3:]) for t in tasks],
        ),
        check("full_task_digest", config["task_hash"], canonical_hash(tasks)),
        check(
            "design_task_table",
            [[str(i + 1), str(t["phase"]), t["id"], t["deliverable"]] for i, t in enumerate(tasks)],
            [
                list(r)
                for r in re.findall(
                    r"^\| (\d+) \| (\d+) \| (exp[^ |]+) \| ([^ |]+) \|$", text.decode(), re.M
                )
            ],
        ),
    ]
    # Hash bytes in rows to keep their retained JSON small.
    rows[0] = check(
        "embedded_yaml_byte_parity",
        canonical_hash(rows[0]["expected"].decode()),
        canonical_hash(queue_bytes.decode()),
    )
    for i, task in enumerate(tasks):
        try:
            prompt = task["prompt"]
            prompt.format(project_root=str(ROOT), date="20261212")
            formatted = all(
                field is None or field in config["prompt_fields"]
                for _, field, _, _ in Formatter().parse(prompt)
            )
        except (KeyError, ValueError, IndexError, AttributeError):
            formatted = False
        failures = task.get("prior_failures", [])
        valid = bool(failures) and all(
            set(f) == {"experiment_id", "verdict", "addressed_by", "retire_if_same_verdict"}
            and all(
                isinstance(f[k], str) and bool(f[k].strip())
                for k in ("experiment_id", "verdict", "addressed_by")
            )
            and type(f["retire_if_same_verdict"]) is bool
            for f in failures
        )
        rows.extend(
            [
                check(task["id"] + ":prompt", True, formatted),
                check(task["id"] + ":prior_failures", True, valid),
                check(task["id"] + ":milestone", "2026.12.854", task.get("milestone")),
            ]
        )
        for gate in task.get("gated_on", []):
            upstream = positions.get(gate["upstream"], len(tasks))
            prompt = tasks[upstream]["prompt"] if upstream < i else ""
            declared = (
                prompt.split("REQUIRED ARTIFACT FIELDS:", 1)[1]
                if "REQUIRED ARTIFACT FIELDS:" in prompt
                else ""
            )
            valid = (
                upstream < i
                and gate["artifact_field"] in re.findall(r"\b[A-Za-z_][A-Za-z_0-9]*\b", declared)
                and set(gate) == {"upstream", "artifact_field", "op", "value"}
                and gate["op"] == "=="
                and type(gate["value"]) is int
                and gate["value"] == 1
            )
            rows.append(check(task["id"] + ":" + gate["artifact_field"], True, valid))
    return rows


def inspect(root: Path, raw: Path) -> Json:
    """Authenticate all retained evidence and preserve private historical roots."""
    progress("authentication_before")
    config = read(ref(root / CONFIG))
    sources = [ref(root / p) for p in [CONFIG, SPEC, *OWNED, TEST]]
    checks = [check("gate_policy", POLICY, config["gate_policy"])]
    for name, digest in config["pins"].items():
        pin = dict(path=str(root / name), sha256=digest)
        sources.append(retain(pin, raw / "authority" / name))
        sources.append(pin)
    queue = authenticated(dict(path=str(root / ACTIVE), sha256=config["pins"][ACTIVE])).read_bytes()
    text = authenticated(dict(path=str(root / DESIGN), sha256=config["pins"][DESIGN])).read_bytes()
    checks.extend(authority(text, queue, config))
    prior = read(config["previous_config_reference"])
    sources.append(config["previous_config_reference"])
    checks.extend(
        [
            check("preserved_v780_v852", prior["history"], config["history"][:-1]),
            check(
                "isolated_generations",
                list(range(780, 854)),
                [h["generation"] for h in config["history"]],
            ),
        ]
    )
    roots = []
    for item in config["history"]:
        pins = [
            retain(pin, raw / "historical" / str(item["generation"]) / name)
            for name, pin in item["sources"].items()
        ]
        sources.extend([*item["sources"].values(), *pins])
        roots.append(dict(generation=item["generation"], sources=pins))
        progress(f"historical_v{item['generation']}_authenticated")
    valid: dict[int, bool] = {}
    records: dict[int, Json] = {}
    for producer in [
        *config["authorities"],
        *config["sealed_audits"],
        *config["lineage_authorities"],
    ]:
        number = producer["experiment_id"]
        value = read(producer["reference"])
        rows = [check(f"exp{number}:{k}", v, value.get(k)) for k, v in producer["expected"].items()]
        copies = [
            retain(
                producer["reference"],
                raw / "retained" / str(number) / Path(producer["reference"]["path"]).name,
            )
        ]
        sources.append(producer["reference"])
        for original in producer["references"]:
            pin = {k: v for k, v in original.items() if k != "field"}
            rows.append(
                check(f"exp{number}:" + original["field"], pin, value.get(original["field"]))
            )
            if Path(pin["path"]).name in {"evaluator_labels.json", "evaluator_vault.json"}:
                continue
            authenticate_operand(pin)
            copies.append(
                retain(pin, raw / "retained" / pin["sha256"].split(":")[1] / Path(pin["path"]).name)
            )
            sources.append(pin)
        for pin in producer.get("operands", []):
            authenticate_operand(pin)
            copies.append(retain(pin, raw / "retained" / str(number) / Path(pin["path"]).name))
            sources.append(pin)
        sources.extend(copies)
        checks.extend(rows)
        valid[number] = bool(rows) and all(r["passed"] for r in rows)
        records[number] = dict(
            experiment_id=number, reference=producer["reference"], sidecars=copies
        )
        progress(f"exp{number}_authenticated")
    assets = [records[n] for n in config["retained_asset_ids"]]
    audits = [records[p["experiment_id"]] for p in config["sealed_audits"]]
    checks.extend(
        [check("retained_assets", 30, len(assets)), check("sealed_audits", 20, len(audits))]
    )
    for diagnostic in config["diagnostic_only"]:
        pin = diagnostic.get("reference") or diagnostic["absence_reference"]
        authenticate_operand(pin)
        sources.append(pin)
        if diagnostic["reference"] is None:
            row = next(
                r
                for r in read(pin)["outcome_rows"]
                if r["experiment_id"] == diagnostic["experiment_id"]
            )
            checks.append(
                check(f"exp{diagnostic['experiment_id']}:missing", "missing", row["disposition"])
            )
    for blocked in config["blocked_only"]:
        pin = blocked["capstone_reference"]
        row = next(
            r for r in read(pin)["outcome_rows"] if r["experiment_id"] == blocked["experiment_id"]
        )
        checks.append(
            check(
                f"exp{blocked['experiment_id']}:blocked", blocked["disposition"], row["disposition"]
            )
        )
        sources.append(pin)
    checks.append(
        check(
            "outcomes_never_authorize",
            True,
            all(
                p["readiness_authority"] is False and p["experiment_id"] not in valid
                for p in [*config["diagnostic_only"], *config["blocked_only"]]
            ),
        )
    )
    history_path = "python/carnot/reporting/historical_contract_inputs.py"
    unchanged = sha256_file(root / history_path) == config["pins"][history_path]
    checks.append(check("historical_contract_inputs_unmodified", True, unchanged))
    scores = {
        k: int(all(valid[n] for n in numbers)) for k, numbers in config["score_assets"].items()
    }
    scores["replay_authority_ready_score"] = int(all(r["passed"] for r in checks))
    tasks = yaml.load(queue, Loader=yaml.CSafeLoader)["tasks"]
    sidecars = [
        table(raw, "authority_tables", dict(checks=checks, historical_input_roots=roots)),
        table(raw, "full_task_objects", tasks),
    ]
    progress("authentication_after")
    return dict(
        gate_policy=POLICY,
        random_seed=10143,
        reproducibility_checksum=canonical_hash(dict(config=config, checks=checks)),
        inspection_root=str(root.absolute()),
        inspection_raw=str(raw.absolute()),
        checks=checks,
        sources=sources,
        authority_scores=scores,
        retained_assets=assets,
        sealed_twenty_audit_references=audits,
        historical_contract_inputs_unmodified=unchanged,
        retained_references={
            f"retained_exp{n}_reference": r["reference"] for n, r in records.items()
        },
        tasks=tasks,
        compact_table_references=sidecars,
        diagnostic_only=config["diagnostic_only"],
        blocked_only=config["blocked_only"],
    )
