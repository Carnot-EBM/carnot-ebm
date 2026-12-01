"""REQ-REPORT-9637: qualify frozen logits without borrowing historical inference.

The pilot uses text lengths alone. Human labels and split roles never enter the
runtime, and projected duration cannot turn a valid resource budget into failure.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np

from carnot.reporting import logit_methods_9126 as methods
from carnot.reporting.current_work_receipt import atomic_json, canonical_hash, sha256_file

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
NAME, TASK = "experiment_9637_v815_logit_runtime", "exp9637-logit-runtime"
CLI = f"scripts/experiments/{NAME}.py"
TEST = "tests/python/test_logit_runtime_9637.py"
OWNED = [
    "python/carnot/reporting/logit_runtime_9637.py",
    "python/carnot/inference/logit_runtime_9637.py",
    "python/carnot/reporting/logit_runtime_runner_9637.py",
    CLI,
]
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
POLICY, SEED = "current_milestone_only_v1", 8159637
INPUTS = [
    (
        "results/experiment_9635_v815_forward_qualification.json",
        "sha256:69a8d47e7080c137c9c8fe2d9ed807c35cbbace1ca9328df063682d14d3368b3",
        "forward_validation_ready_score",
    ),
    (
        "results/experiment_9633_v815_contract.json",
        "sha256:b1936b76116f1246305798b2d715a9d57f80c397f441c8b67448d50608c9fa76",
        "static_methods_ready_score",
    ),
    (
        "results/experiment_9126_v778_logit_methods.json",
        "sha256:16cd3742f2ec4dea0d67b6503e3d9e4dd84f7a3898fdbe15087065208ed1a1fb",
        "methods_ready_score",
    ),
]


def progress(phase: str) -> None:
    """Flush boundaries so a parent can distinguish slow native work from a stall."""
    print(f"[exp9637] phase={phase}", flush=True)


def check(path: Path, field: str, expected: Any, observed: Any) -> Json:
    """Keep absent evidence distinct from an observed zero at every trust boundary."""
    return dict(
        check=field,
        upstream=path.stem,
        **methods.ref(path),
        artifact_field=field,
        op="==",
        expected=expected,
        observed=observed,
        passed=type(expected) is type(observed) and expected == observed,
    )


def freeze(rows: list[Json]) -> list[Json]:
    """Text-length quantiles avoid selection by human outcomes or train/test role."""
    ordered = sorted(
        rows,
        key=lambda r: (len(r["question"].encode()) + len(r["answer_text"].encode()), r["unit_id"]),
    )
    return [dict(ordered[round(i * (len(ordered) - 1) / 5)]) for i in range(6)] if ordered else []


def inspect(root: Path) -> Json:
    """Authenticate producer bytes before using fields or transitive roster references."""
    checks, refs, roster = [], [], []
    for name, pin, field in INPUTS:
        path = root / name
        byte = check(path, "sha256", pin, methods.ref(path)["sha256"] or "missing_file")
        checks.append(byte)
        refs.append(dict(methods.ref(path), imported_fields=[field]))
        if byte["passed"]:
            value = json.loads(path.read_bytes())
            checks.append(check(path, field, 1, value.get(field, "missing_field")))
    if all(r["passed"] for r in checks):
        protocol = json.loads((root / INPUTS[2][0]).read_bytes())["protocol_reference"]
        path = Path(protocol["path"])
        checks.append(check(path, "sha256", protocol["sha256"], methods.ref(path)["sha256"]))
        refs.append(
            dict(protocol, imported_fields=["tokenizer", "caps", "prefix_bytes_hex", "chunk_size"])
        )
        checks.append(
            check(path, "frozen_protocol", methods.protocol(), json.loads(path.read_bytes()))
        )
        historical = methods.inspect(root)
        checks.extend(historical["checks"])
        refs.extend(historical["source_references"])
        if all(r["passed"] for r in checks):
            upstream = json.loads((root / methods.UPSTREAM).read_bytes())
            source = upstream["inference_view_reference"]
            raw = json.loads(Path(source["path"]).read_bytes())["rows"]
            roster = [
                {k: r[k] for k in ("unit_id", "qid", "sibling", "question", "answer_text")}
                for r in raw
            ]
            checks.append(
                check(
                    Path(source["path"]),
                    "900_unique_units",
                    900,
                    len({r["unit_id"] for r in roster}),
                )
            )
    return dict(
        checks=checks,
        sources=refs,
        roster=roster,
        pilot=freeze(roster),
        protocol=methods.protocol(),
        random_seed=SEED,
    )


def prepare(model: Any, row: Json) -> Json:
    """Append retained answer IDs directly so prefix retokenization cannot shift them."""
    tokenize = lambda b: list(model.tokenize(b, add_bos=False, special=False))
    question = tokenize(row["question"].encode())[:256]
    answer = tokenize(row["answer_text"].encode())[:768]
    if not answer:
        raise ValueError("empty_answer")
    prefix = b"Question:\n" + model.detokenize(question) + b"\nAnswer:\n"
    return dict(
        question_tokens=question,
        answer_tokens=answer,
        prefix_tokens=tokenize(prefix),
        prefix_bytes_hex=prefix.hex(),
    )


def forward(model: Any, value: Json, chunk: int) -> Json:
    """Score each answer token from its predecessor, with no terminal or sampled token."""
    model.reset()
    model._ctx.kv_cache_clear()
    prefix, answer = value["prefix_tokens"], value["answer_tokens"]
    tokens = prefix + answer[:-1]
    began = time.monotonic()
    for start in range(0, len(tokens), chunk):
        if start % 128 == 0:
            progress(f"forward_chunk{chunk}_{start}/{len(tokens)}")
        model.eval(tokens[start : start + chunk])
    forward_s = time.monotonic() - began
    logits = np.asarray(model.scores[len(prefix) - 1 : len(tokens)], dtype=np.float64).copy()
    if logits.shape != (len(answer), model.n_vocab()) or not np.isfinite(logits).all():
        raise ValueError("nonfinite_or_incomplete_logits")
    began = time.monotonic()
    stream = methods.Stream(model.n_vocab(), len(prefix))
    for start in range(0, len(answer), 128):
        end = min(start + 128, len(answer))
        stream.add(
            logits[start:end],
            answer[start:end],
            list(range(len(prefix) + start - 1, len(prefix) + end - 1)),
        )
    return dict(
        logits=logits,
        statistics=stream.finish(),
        forward_s=forward_s,
        reduction_s=time.monotonic() - began,
        evaluated_tokens=len(tokens),
        native_eval_calls=math.ceil(len(tokens) / chunk),
    )


def exercise(model: Any, pilot: list[Json], raw: Path) -> list[Json]:
    """Retain full-vocabulary comparisons and measured persistence costs for each unit."""
    rows = []
    for index, item in enumerate(pilot):
        progress(f"pilot_before_{index}")
        prepared = prepare(model, item)
        serial, chunked = forward(model, prepared, 1), forward(model, prepared, 128)
        repeated = prepare(model, item)
        parity = bool(np.allclose(serial["logits"], chunked["logits"], atol=1e-5, rtol=1e-4))
        row = dict(
            unit_id=item["unit_id"],
            qid=item["qid"],
            group_id=item["qid"],
            sibling=item["sibling"],
            arm="frozen_forward",
            condition="serial_vs_chunk128",
            seed=SEED,
            token_ids_identical=prepared == repeated,
            first_answer_position=len(prepared["prefix_tokens"]) - 1,
            token_ids=prepared["answer_tokens"],
            prefix_tokens=prepared["prefix_tokens"],
            full_vocabulary=model.n_vocab(),
            max_abs_error=float(np.max(np.abs(serial["logits"] - chunked["logits"]))),
            parity=parity,
            finite_reductions=True,
            statistics=chunked["statistics"],
            forward_s=chunked["forward_s"],
            serial_s=serial["forward_s"],
            reduction_s=chunked["reduction_s"],
            evaluated_tokens=chunked["evaluated_tokens"],
            native_eval_calls=serial["native_eval_calls"] + chunked["native_eval_calls"],
            passed=parity and prepared == repeated,
            status="completed",
            exclusion_reason=None,
            censor_reason=None,
        )
        row.update(absolute_metric=int(row["passed"]), numerator=int(row["passed"]), denominator=1)
        began = time.monotonic()
        encoded = json.dumps(row, allow_nan=False).encode()
        row["serialization_s"] = time.monotonic() - began
        began = time.monotonic()
        atomic_json(raw / f"pilot-{index}.json", row)
        row["checkpoint_s"] = time.monotonic() - began
        row["storage_bytes"] = len(encoded)
        rows.append(row)
        progress(f"pilot_after_{index}")
    return rows


def budgets(lengths: list[Json], cost: Json) -> list[Json]:
    """Count complete lexical populations; wall-clock projections are measurements only."""
    qids = sorted({r["qid"] for r in lengths})
    rows = []
    for index, shard in enumerate("ABC"):
        selected = [r for r in lengths if r["qid"] in qids[index * 100 : (index + 1) * 100]]
        tokens = sum(r["total_tokens"] for r in selected)
        storage = 300 * cost["bytes_per_answer"]
        complete = (
            len(qids) == 300
            and len(selected) == 300
            and all(
                sum(r["qid"] == q for r in selected) == 3
                for q in qids[index * 100 : (index + 1) * 100]
            )
        )
        rows.append(
            dict(
                shard=shard,
                qid_count=len({r["qid"] for r in selected}),
                answer_count=len(selected),
                capped_tokens=tokens,
                **cost,
                measured_storage_bytes=storage,
                projected_shard_s=cost["load_s"]
                + tokens * cost["worst_token_s"]
                + 300 * (cost["checkpoint_s"] + cost["serialization_s"]),
                timing_is_gate=False,
                passed=complete
                and cost["memory_headroom_bytes"] > 0
                and cost["free_disk_bytes"] >= 2 * 1024**3 + storage,
            )
        )
    return rows
