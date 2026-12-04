"""REQ-REPORT-9726-V822: authenticate frozen inputs and independently replay evidence.

Only question and answer text reach the tokenizer. Identities and original roles
travel beside the features so downstream fitting cannot silently change its split.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from carnot.reporting import logit_methods_9126 as methods
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
POLICY, SEED = "current_milestone_only_v1", 8229726
NAME = "experiment_9726_v822_logits_a"
CLI, TEST = f"scripts/experiments/{NAME}.py", "tests/python/test_logits_shard_v822.py"
OWNED = [
    "python/carnot/reporting/logits_shard_v822.py",
    "python/carnot/inference/logits_shard_v822.py",
    "python/carnot/reporting/logits_shard_runner_v822.py",
    CLI,
]
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PINS = {
    "results/experiment_9723_v822_contract.json": "sha256:a1b1d2075aff98255e579cd8c95a224b027f7b4d1c5c61df5153019f7f3fa503",
    "results/experiment_9724_v822_logit_runtime.json": "sha256:bbc5f68033127cda7d870745a346f328d8f2a7dbebfca12ed6d96bab64ae9112",
}
ref = methods.ref


def progress(phase: str) -> None:
    """Flush progress because native CUDA calls can otherwise look abandoned."""
    print("[v822-logits] phase=" + phase, flush=True)


def read(reference: Json) -> Any:
    """Decode only authenticated bytes; absence is different from observed zero."""
    path = Path(reference["path"])
    if not path.is_file() or sha256_file(path) != reference["sha256"]:
        raise ValueError("source_drift:" + str(path))
    return json.loads(path.read_bytes())


def select(rows: list[Json], shard: str) -> list[Json]:
    """Require the full frozen population before taking a lexical third."""
    qids = sorted({r["qid"] for r in rows})
    siblings = {r["sibling"] for r in rows}
    if (
        len(rows) != 900
        or len({r["unit_id"] for r in rows}) != 900
        or len(qids) != 300
        or len(siblings) != 3
        or any(r["role"] not in ["TRAIN", "CAL", "TEST"] for r in rows)
        or any({r["sibling"] for r in rows if r["qid"] == q} != siblings for q in qids)
        or any(len({r["role"] for r in rows if r["qid"] == q}) != 1 for q in qids)
    ):
        raise ValueError("incomplete_or_duplicate_roster")
    start = "ABC".index(shard) * 100
    keys = ["unit_id", "qid", "sibling", "question", "answer_text", "role", "group_id"]
    return sorted(
        [{k: r[k] for k in keys} for r in rows if r["qid"] in qids[start : start + 100]],
        key=lambda r: (r["qid"], r["sibling"]),
    )


def operand(path: Path, field: str, expected: Any, observed: Any) -> Json:
    """Keep every failed prerequisite operand visible in a terminal refusal."""
    return dict(methods.check(path, field, expected, observed, field), upstream=path.stem)


def inspect(root: Path, shard: str = "A") -> Json:
    """Bind both current authorities, original text/roles, and native execution bytes."""
    work: Json = dict(checks=[], sources=[], roster=[], config={}, shard=shard)
    try:
        upstream = []
        for name, digest in PINS.items():
            path = root / name
            work["checks"].append(operand(path, "sha256", digest, ref(path)["sha256"]))
            reference = dict(path=str(path), sha256=digest)
            upstream.append(read(reference))
            work["sources"].append(reference)
        contract, runtime = upstream
        for source, path, fields in [
            (contract, root / next(iter(PINS)), ["source_ready_score"]),
            (runtime, root / list(PINS)[1], ["logit_runtime_ready_score", "shard_feasible_score"]),
        ]:
            for field in fields:
                work["checks"].append(operand(path, field, 1, source.get(field, "missing_field")))
        runtime_work = runtime["work"]
        work.update(
            config=runtime["qualified_runtime_config"],
            model=runtime_work["model"],
            native_libraries=runtime_work["native_libraries"],
            protocol=runtime_work["protocol"],
        )
        for source in [*runtime["source_references"], contract["work_reference"]]:
            path = Path(source["path"])
            if sha256_file(path) != source["sha256"]:
                raise ValueError("source_drift:" + str(path))
            work["sources"].append(source)
        original_ref = next(
            r
            for r in work["sources"]
            if Path(r["path"]).name == "experiment_9124_v778_contract.json"
        )
        original = read(original_ref)
        rows = read(original["inference_view_reference"])["rows"]
        roles = {}
        for key in ["shard_a_roster_reference", "shard_b_roster_reference"]:
            roles.update({r["unit_id"]: r for r in read(original[key])["rows"]})
            work["sources"].append(original[key])
        work["sources"].append(original["inference_view_reference"])
        combined = [
            dict(r, role=roles[r["unit_id"]]["role"], group_id=roles[r["unit_id"]]["group_id"])
            for r in rows
        ]
        work["roster"] = select(combined, shard)
        work["raw_qids"] = sorted({r["qid"] for r in rows})[:20]
        config = work["config"]
        valid = (
            work["protocol"] == methods.protocol()
            and config["mode"] == "single_pass_padded_n256_cap1024"
            and config["pad_length"] == 256
            and config["reset_method"] == "memory_clear"
            and config["cuda_device_index"] == 0
            and config["llama_kwargs"]["main_gpu"] == 0
            and config["llama_kwargs"]["n_gpu_layers"] == -1
        )
        work["checks"].append(operand(root / list(PINS)[1], "qualified_config", True, valid))
    except (OSError, ValueError, KeyError, TypeError, StopIteration) as error:
        work["checks"].append(operand(root, "authority_available", True, str(error)))
    work["binding"] = canonical_hash({k: work[k] for k in ["sources", "roster", "config", "shard"]})
    return work


def statistics(z: Any, tokens: list[int], prefix: int, raw: bool) -> Json:
    """Stream only real answer positions while keeping cross-chunk adjacent pairs."""
    stream = methods.Stream(z.shape[1], prefix, raw_positions=range(8) if raw else ())
    for start in range(0, len(tokens), 128):
        end = min(start + 128, len(tokens))
        progress(f"reduce_chunk_{start}_{end}")
        stream.add(
            z[start:end], tokens[start:end], list(range(prefix + start - 1, prefix + end - 1))
        )
    return dict(stream.finish(), prefix_length=prefix, raw_required=raw)


def save_statistics(raw: Path, unit: str, value: Json) -> Json:
    """Binary full vectors avoid enormous JSON and retain exact reducer inputs."""
    raw.mkdir(parents=True, exist_ok=True)
    value = dict(value)
    samples = value.pop("raw_samples")
    value["raw_vectors"] = None
    if samples:
        path = raw / (unit + ".npy")
        np.save(path, np.asarray([r["logits"] for r in samples], dtype="<f8"), allow_pickle=False)
        value["raw_vectors"] = ref(path)
    path = raw / (unit + ".json")
    atomic_json(path, value)
    return ref(path)


def verify_statistics(reference: Json) -> Json:
    """Independently recompute scalar formulas and sampled full-vocabulary reductions."""
    value = read(reference)
    rows = value["token_statistics"]
    n = value["token_count"]
    if n != len(rows) or not n or n > 768:
        raise ValueError("nonempty_forward_required")
    spill = [-a["selected_logit"] + b["logsumexp"] for a, b in zip(rows, rows[1:])]
    features = [
        math.log1p(n),
        float(np.mean([r["nll"] for r in rows])),
        float(np.mean([r["entropy"] for r in rows])),
        max(r["entropy"] for r in rows),
        float(np.mean([r["marginal_energy"] for r in rows])),
        float(np.mean(np.abs(spill))) if spill else None,
        int(not spill),
    ]
    if features != value["features"] or spill != value["spill"]:
        raise ValueError("aggregate_drift")
    for i, row in enumerate(rows):
        if (
            row["answer_position"] != i
            or row["prediction_position"] != value["prefix_length"] + i - 1
            or not 0 <= row["token_id"] < row["vocabulary_size"]
            or not math.isclose(row["nll"], row["logsumexp"] - row["selected_logit"], abs_tol=1e-10)
            or row["marginal_energy"] != -row["logsumexp"]
            or not all(
                math.isfinite(row[k]) for k in ["nll", "entropy", "logsumexp", "selected_logit"]
            )
        ):
            raise ValueError("token_statistic_drift")
    reference = value["raw_vectors"]
    if bool(reference) != bool(value["raw_required"]):
        raise ValueError("raw_sample_missing")
    if reference:
        path = Path(reference["path"])
        if sha256_file(path) != reference["sha256"]:
            raise ValueError("raw_vector_drift")
        z = np.load(path, allow_pickle=False)
        if z.shape != (min(8, n), rows[0]["vocabulary_size"]):
            raise ValueError("raw_vector_shape")
        for vector, row in zip(z, rows, strict=False):
            digest = "sha256:" + hashlib.sha256(vector.astype("<f8").tobytes()).hexdigest()
            centered = vector - max(vector)
            norm = math.log(math.fsum(np.exp(centered)))
            entropy = -float(np.sum(np.exp(centered - norm) * (centered - norm)))
            if (
                digest != row["full_vector_sha256"]
                or float(vector[row["token_id"]]) != row["selected_logit"]
                or not math.isclose(max(vector) + norm, row["logsumexp"], abs_tol=1e-10)
                or not math.isclose(entropy, row["entropy"], abs_tol=1e-10)
            ):
                raise ValueError("raw_reduction_drift")
    return value


def resume(work: Json, raw: Path) -> list[Json]:
    """Resume only identical inputs and authenticated already completed records."""
    path = raw / "checkpoint.json"
    if not path.exists():
        return []
    value = json.loads(path.read_bytes())
    rows = value["rows"]
    ids = [r["unit_id"] for r in rows]
    if (
        value["binding"] != work["binding"]
        or len(ids) != len(set(ids))
        or any(unit not in {r["unit_id"] for r in work["roster"]} for unit in ids)
    ):
        raise ValueError("resume_binding_or_identity_drift")
    for row in rows:
        if row["status"] == "completed":
            verify_statistics(row["statistics_reference"])
    return rows


def verify_rows(work: Json, rows: list[Json]) -> Json:
    """Completeness is measured against the intended roster, never surviving rows."""
    expected = work["roster"]
    if len(rows) != len(expected) or [r["unit_id"] for r in rows] != [
        r["unit_id"] for r in expected
    ]:
        raise ValueError("shard_roster_drift")
    for row, original in zip(rows, expected, strict=True):
        if any(row[k] != original[k] for k in ["qid", "sibling", "role", "group_id"]):
            raise ValueError("source_identity_drift")
        if row["status"] == "completed":
            value = verify_statistics(row["statistics_reference"])
            if (
                value["features"] != row["features"]
                or value["token_count"] != row["token_count"]
                or value["raw_required"] != (row["qid"] in work["raw_qids"])
            ):
                raise ValueError("row_statistic_drift")
    completed = sum(r["status"] == "completed" for r in rows)
    return dict(
        intended=len(expected),
        attempted=sum(r["status"] not in ["censored", "pending"] for r in rows),
        completed=completed,
        failed=sum(r["status"] == "failed" for r in rows),
        censored=sum(r["status"] == "censored" for r in rows),
        effective_independent_groups=len({r["qid"] for r in rows if r["status"] == "completed"}),
    )
