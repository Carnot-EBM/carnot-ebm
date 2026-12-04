"""REQ-REPORT-9750-EXPOSURE/BLIND: select recorded-history-disjoint text before labels.

Independence means exclusion against the recorded exposure inventory; undocumented
access and model pretraining remain unknown. Corpus annotations are decoded only
by the evaluator after authenticating every persisted public authority file.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import hashlib
import json
import os
from pathlib import Path
import re
import time
from typing import Any
import unicodedata

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
HISTORY = "results/raw/experiment_9738_v823_ragtruth_cohort_authority/exposure_inventory.json"
TASKS = ("QA", "Data2txt", "Summary")
SIBLINGS = ("llama-2-7b-chat", "llama-2-13b-chat", "llama-2-70b-chat", "mistral-7B-instruct")
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PUBLIC_FIELDS = re.compile(
    r'"(id|source_id|model|quality|response|split)"\s*:\s*("(?:\\.|[^"\\])*")'
)
EXPOSURE_FIELDS = re.compile(
    r'"(source_id|source_ids|known_source_ids|source_info|evidence_passage|source_bytes|normalized_contents|prompt|question|passages)"\s*:\s*'
)
QUOTAS = (140, 80, 80)
# Each task's TRAIN/CAL/TEST allocations across shards sum to its fixed quota.
GRID = (
    ((24, 23, 23), (8, 7, 8), (15, 16, 16)),
    ((13, 14, 13), (5, 4, 5), (9, 9, 8)),
    ((13, 13, 14), (4, 5, 4), (9, 9, 9)),
)


def progress(phase: str) -> None:
    """Flush phase boundaries so operators can distinguish slow work from a stall."""
    print(f"[exp9750] {phase}", flush=True)


def hash_value(value: Any) -> str:
    """Use one canonical serialization to bind semantic protocol and role values."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def reference(path: Path) -> Json:
    """Stream exact bytes so hashing a pinned GGUF does not duplicate it in memory."""
    digest = hashlib.sha256()
    heartbeat = time.monotonic()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
            if time.monotonic() - heartbeat >= 60:
                progress(f"hashing {path}")
                heartbeat = time.monotonic()
    return dict(path=str(path.resolve()), sha256="sha256:" + digest.hexdigest())


def seal_file(path: Path, value: Json) -> Json:
    """Reject replacement of immutable evidence and publish complete bytes atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text() != blob:
            raise ValueError("immutable seal drift")
    else:
        temporary = path.with_suffix(".tmp")
        with temporary.open("w") as stream:
            stream.write(blob)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        temporary.unlink()
    return reference(path)


def prose(value: Any) -> str:
    """Keep prose values, including reviews and questions, without JSON key boilerplate."""
    if isinstance(value, dict):
        return "\n".join(prose(x) for x in value.values())
    if isinstance(value, list):
        return "\n".join(prose(x) for x in value)
    return value if isinstance(value, str) else ""


def shingles(value: Any) -> set[tuple[str, ...]]:
    """Match exactly twelve words; short common phrases cannot exclude whole sources."""
    words = unicodedata.normalize("NFKC", prose(value)).casefold().split()
    return {tuple(words[i : i + 12]) for i in range(len(words) - 11)}


def records(path: Path) -> list[Json]:
    """Decode annotation-free sources, or evaluator rows only after the public seal."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def public_responses(path: Path) -> list[Json]:
    """Decode only whitelisted string tokens, never annotation arrays or nested fields.

    The regex consumes each entire escaped JSON string, so a response containing
    quoted field names cannot impersonate metadata or expose outcome annotations.
    """
    return [
        {m[1]: json.loads(m[2]) for m in PUBLIC_FIELDS.finditer(line)}
        for line in path.read_text().splitlines()
    ]


def inventory(root: Path, catalog: list[Json], responses: list[Json]) -> Json:
    """Authenticate all historical files and reconstruct exclusions without outcome access."""
    historical = root / HISTORY
    manifest = json.loads(historical.read_text())
    ids = set(manifest["source_ids"]) | {r["source_id"] for r in responses if r["split"] == "train"}
    tokens: set[tuple[str, ...]] = set()
    heartbeat = time.monotonic()
    for ref in manifest["files"]:
        path = Path(ref["path"])
        assert reference(path) == ref, "historical exposure hash mismatch"
        blob = path.read_text()
        for match in EXPOSURE_FIELDS.finditer(blob):
            value, _ = json.JSONDecoder().raw_decode(blob[match.end() :])
            if match[1] in ("source_id", "source_ids", "known_source_ids"):
                ids.update(str(x) for x in (value if isinstance(value, list) else [value]))
            else:
                if match[1] in ("source_bytes", "normalized_contents"):
                    value = [
                        bytes.fromhex(x).decode()
                        for x in (value.values() if isinstance(value, dict) else [value])
                    ]
                tokens.update(shingles(value))
        if time.monotonic() - heartbeat >= 60:
            progress(f"exposure inventory {path}")
            heartbeat = time.monotonic()
    for source in catalog:
        if source["source_id"] in ids:
            tokens.update(shingles(source["source_info"]))
    return dict(
        source_ids=sorted(ids),
        shingles=sorted(tokens),
        files=manifest["files"],
        historical_reference=reference(historical),
        normalization="NFKC/casefold/whitespace; string values only; exactly 12 words",
        limitations=["undocumented exposure and model pretraining are unknown"],
    )


def lengths(model: Any, prompt: str, answer: str) -> Json:
    """Count the literal collected text using the embedded vocabulary, without generation."""
    return dict(
        total_tokens=len(
            model.tokenize((prompt + "\n\n" + answer).encode(), add_bos=False, special=False)
        ),
        answer_tokens=len(model.tokenize(answer.encode(), add_bos=False, special=False)),
    )


def eligible(
    catalog: list[Json], responses: list[Json], inv: Json, model: Any
) -> tuple[list[Json], Json]:
    """Qualify test identities using exposure, quality and lengths, independently of outcomes."""
    groups: dict[str, list[Json]] = {}
    for row in responses:
        if row["split"] == "test" and row["model"] in SIBLINGS and row["quality"] == "good":
            groups.setdefault(row["source_id"], []).append(row)
    ids, overlap = set(inv["source_ids"]), set(map(tuple, inv["shingles"]))
    result: list[Json] = []
    rejected = dict(exposure=0, siblings=0, tokens=0)
    heartbeat = time.monotonic()
    for source in catalog:
        sid = source["source_id"]
        if time.monotonic() - heartbeat >= 60:
            progress(f"filtering {sid} eligible={len(result)}")
            heartbeat = time.monotonic()
        if source["task_type"] not in TASKS or sid not in groups:
            continue
        if sid in ids or shingles(source["source_info"]) & overlap:
            rejected["exposure"] += 1
            continue
        siblings = sorted(groups[sid], key=lambda r: (SIBLINGS.index(r["model"]), r["id"]))
        chosen = {r["model"]: r for r in reversed(siblings)}
        ordered = [chosen[m] for m in SIBLINGS if m in chosen][:3]
        if len(ordered) != 3:
            rejected["siblings"] += 1
            continue
        measured = [dict(r, **lengths(model, source["prompt"], r["response"])) for r in ordered]
        if any(r["total_tokens"] > 1024 for r in measured):
            rejected["tokens"] += 1
            continue
        result.append(
            dict(
                source_id=sid,
                task_type=source["task_type"],
                passages=prose(source["source_info"]),
                prompt=source["prompt"],
                responses=measured,
            )
        )
    return result, rejected


def rank(salt: str, sid: str) -> str:
    """Separate deterministic identity permutations so task roles cannot follow outcomes."""
    return hashlib.sha256((f"v824-ragtruth-{salt}|" + sid).encode()).hexdigest()


def partition(candidates: list[Json]) -> Json:
    """Freeze prospective quotas, balanced shard grids and shared CAL/TEST identities."""
    grouped = {
        task: sorted(
            (x for x in candidates if x["task_type"] == task),
            key=lambda x: rank("select", x["source_id"]),
        )
        for task in TASKS
    }
    if any(len(grouped[t]) < quota for t, quota in zip(TASKS, QUOTAS, strict=True)):
        return dict(questions=[], rows=[])
    questions, responses = [], {}
    for task, quota, grid in zip(TASKS, QUOTAS, GRID, strict=True):
        chosen = grouped[task][:quota]
        offset = 0
        for role, allocation in zip(("TRAIN150", "CAL50", "TEST100"), grid, strict=True):
            for shard, count in enumerate(allocation):
                for item in chosen[offset : offset + count]:
                    sid = item["source_id"]
                    questions.append(
                        dict(
                            source_id=sid,
                            task_type=task,
                            passages=item["passages"],
                            prompt=item["prompt"],
                            static_role=role,
                            online_role=role,
                            shard=shard,
                        )
                    )
                    responses[sid] = item["responses"]
                offset += count
    stream: list[tuple[float, str, str, Json]] = []
    for task, count in zip(TASKS, (47, 27, 26), strict=True):
        train = sorted(
            (q for q in questions if q["task_type"] == task and q["static_role"] == "TRAIN150"),
            key=lambda q: rank("online", q["source_id"]),
        )
        for q in train[:count]:
            q["online_role"] = "TRAIN100"
        rest = train[count:]
        stream.extend(((i + 0.5) / len(rest), task, q["source_id"], q) for i, q in enumerate(rest))
    for i, (_, _, _, q) in enumerate(sorted(stream)):
        q["online_role"] = f"STREAM{i // 5 + 1:02d}"
    questions.sort(key=lambda q: (q["shard"], rank("roster", q["source_id"])))
    rows = []
    for i, q in enumerate(questions):
        q["order"] = i
        for r in responses[q["source_id"]]:
            rows.append(
                dict(
                    unit_id="ragtruth:" + r["id"],
                    qid=q["source_id"],
                    response_id=r["id"],
                    task_type=q["task_type"],
                    sibling=r["model"],
                    question=q["prompt"],
                    answer_text=r["response"],
                    total_tokens=r["total_tokens"],
                    answer_tokens=r["answer_tokens"],
                    static_role=q["static_role"],
                    online_role=q["online_role"],
                    order=i,
                )
            )
    return dict(questions=questions, rows=rows)


def protocol() -> Json:
    """Pre-register comparisons; paper anchors motivate hypotheses, not measured benefits."""
    static: Json = dict(
        primary=dict(arm="raw_energy", features=[0, 4, 5, 6]),
        matched_controls=dict(probability_length=[0, 1, 2, 3], raw_energy_donor=[0, 4, 5, 6]),
        secondary=dict(
            combined=list(range(7)),
            combined_donor=list(range(7)),
            prevalence=[],
            kan_tsl_energy=dict(
                input="raw_energy scalar",
                architecture="1D-KAN cubic B-spline",
                loss="Temperature-Scaled Loss",
                citation="https://arxiv.org/abs/2503.01195",
                grid_intervals=8,
                grid_range=[-3, 3],
                temperature=1.0,
                fit="TRAIN only; fixed grid on TRAIN-standardized scalar; same L2 and optimizer; no TEST tuning",
            ),
        ),
        anchors=["https://arxiv.org/abs/2512.15605", "https://arxiv.org/abs/2602.18671"],
        feature_names=[
            "log1p_answer_length",
            "mean_nll",
            "mean_entropy",
            "max_entropy",
            "mean_marginal_energy",
            "mean_absolute_spill",
            "no_adjacent_pair",
        ],
        binary_energy="E(0)=0; E(1)=-theta.phi; Z=1+exp(theta.phi); p(error)=sigmoid(theta.phi)",
        fit=dict(
            objective="mean binary logloss + .005*sum(nonintercept theta^2)",
            transform="TRAIN-only mean/std ddof0; constant scale1",
            optimizer="L-BFGS-B",
            maxiter=2000,
            gtol=1e-7,
            ftol=1e-12,
            initialization="zeros",
        ),
        calibration=dict(
            temperatures=[0.5, 1, 2, 4],
            criterion="CAL logloss; ascending ties",
            accept_lte=0.1,
            reject_gte=0.9,
            zero_accepted="undefined risk fails acceptance",
        ),
        donor_labels="sorted whole TRAIN qids cyclic successor, siblings fixed, never CAL/TEST",
        acceptance=dict(
            bootstrap_draws=10000,
            seed=9750,
            sampling_unit="TEST100 qid with all3 siblings",
            tail=0.05 / 2,
            brier_improvement="control minus raw_energy",
            require_both_lower_bounds_gt=0,
            no_accepted_risk_increase=True,
            accepted_risk="hallucination fraction at calibrated p(error)<=0.1",
            risk_comparison="raw_energy TEST risk <= each matched control TEST risk",
        ),
        selection="fit TRAIN150 only; tune/calibrate CAL50 only; evaluate TEST100 once",
        prior_panel="V776 and V822 exposed development; no independent evidence or retargeting",
    )
    online = dict(
        primary="raw_energy",
        controls=["probability_length", "raw_energy_donor"],
        secondary=list(static["secondary"]),
        init=100,
        streams=[5] * 10,
        guard=50,
        retention=100,
        seed=9750,
        order="sealed task-stratified SHA256(v824-ragtruth-online|source_id)",
        release="predict all3 siblings before each qid label release",
        updates="TRAIN100 init, then cumulative released STREAM labels only; same fixed fit objective/optimizer; donor permutes only released training qids",
        guard_rule="CAL50 accepts update iff logloss does not increase; otherwise retain prior parameters",
        evaluation="fixed CAL50 guard and shared TEST100 retention after each block; no TEST-based selection",
        calibration="same pre-registered CAL50 temperature grid; no TEST tuning",
    )
    return dict(
        static=static,
        online=online,
        descriptive_slices=list(TASKS),
        slice_claim="descriptive only; no task-specific selection or multiplicity-adjusted superiority claims",
        selection_quotas=dict(zip(TASKS, QUOTAS, strict=True)),
        static_hash=hash_value(static),
        online_hash=hash_value(online),
        label_access="evaluator sidecar only; collection/training tasks never read it; labels released only by evaluator",
        generated_tokens=0,
    )


def verify_seal(seal_ref: Json) -> bool:
    """Authenticate public bytes before an evaluator can open annotations."""
    path = Path(seal_ref["path"])
    assert reference(path) == seal_ref, "authority seal mismatch"
    seal = json.loads(path.read_text())
    for key in (
        "public_roster_reference",
        "shard_a_roster_reference",
        "shard_b_roster_reference",
        "shard_c_roster_reference",
        "protocol_reference",
    ):
        assert reference(Path(seal[key]["path"])) == seal[key], "public seal mismatch"
    return True


def evaluator(path: Path, public: Json, seal_ref: Json) -> Json:
    """Decode outcomes only after the complete public role/protocol seal is durable."""
    assert verify_seal(seal_ref)
    wanted = {r["response_id"] for r in public["rows"]}
    labels = {r["id"]: int(len(r["labels"]) > 0) for r in records(path) if r["id"] in wanted}
    assert set(labels) == wanted, "missing evaluator labels"
    return dict(
        labels=labels,
        label_definition="int(len(labels)>0)",
        public_seal_reference=seal_ref,
        roles_sealed_before_label_access=True,
    )


def load_tokenizer(**kwargs: Any) -> Any:
    """Load the pinned embedded vocabulary rather than a surrogate tokenizer."""
    from llama_cpp import Llama

    return Llama(**kwargs)


def build(
    root: Path, raw: Path, model_path: Path, factory: Callable[..., Any] = load_tokenizer
) -> Json:
    """Seal selection and protocol first, then create a separate evaluator-only outcome file."""
    began = time.monotonic()
    phases: Json = {}
    source_path, response_path = (
        root / "data/ragtruth/source_info.jsonl",
        root / "data/ragtruth/response.jsonl",
    )
    inputs = [reference(source_path), reference(response_path)]
    catalog, responses = records(source_path), public_responses(response_path)
    progress("exposure_inventory_before")
    inv = inventory(root, catalog, responses)
    inv_ref = seal_file(raw / "exposure_inventory.json", inv)
    phases["exposure_inventory_complete"] = time.monotonic() - began
    progress(f"exposure_inventory_after files={len(inv['files'])} ids={len(inv['source_ids'])}")
    progress("model_hash_before")
    model_ref = reference(model_path)
    progress("model_hash_after tokenizer_load_before vocab_only=True n_gpu_layers=0")
    model = factory(model_path=str(model_path), vocab_only=True, n_gpu_layers=0, verbose=False)
    phases["tokenizer_loaded"] = time.monotonic() - began
    progress("tokenizer_load_after token_filter_before")
    try:
        candidates, rejected = eligible(catalog, responses, inv, model)
    finally:
        model.close()
    public = partition(candidates)
    ids = {q["source_id"] for q in public["questions"]}
    exposed = set(map(tuple, inv["shingles"]))
    shingle_overlap = sum(bool(shingles(q["passages"]) & exposed) for q in public["questions"])
    id_overlap = len(ids & set(inv["source_ids"]))
    independent = len(ids) == 300 and id_overlap == 0 and shingle_overlap == 0
    phases["token_filter_complete"] = time.monotonic() - began
    progress(
        f"token_filter_after eligible={len(candidates)} selected={len(ids)} public_seal_before"
    )
    seal = dict(
        public_roster_reference=seal_file(raw / "public_roster.json", public),
        protocol_reference=seal_file(raw / "protocol.json", protocol()),
        role_hash=hash_value(public["questions"]),
    )
    for i, shard in enumerate("abc"):
        seal[f"shard_{shard}_roster_reference"] = seal_file(
            raw / f"shard_{shard}.json",
            dict(
                questions=public["questions"][i * 100 : (i + 1) * 100],
                rows=public["rows"][i * 300 : (i + 1) * 300],
            ),
        )
    seal_ref = seal_file(raw / "seal.json", seal)
    phases["public_roles_sealed"] = time.monotonic() - began
    progress("public_seal_after evaluator_before")
    evaluation = (
        evaluator(response_path, public, seal_ref)
        if independent
        else dict(
            labels={},
            roles_sealed_before_label_access=False,
            skipped="independent300 precondition failed",
        )
    )
    labels_ref = seal_file(raw / "evaluator_labels.json", evaluation)
    phases["evaluator_complete"] = time.monotonic() - began
    progress("evaluator_after")
    return dict(
        **seal,
        seal_reference=seal_ref,
        evaluator_label_reference=labels_ref,
        inventory_reference=inv_ref,
        inputs=inputs,
        model_reference=model_ref,
        phase_timings_s=phases,
        question_count=len(ids),
        response_count=len(public["rows"]),
        task_type_counts=dict(Counter(q["task_type"] for q in public["questions"])),
        eligible_candidate_count=len(candidates),
        eligible_task_type_counts=dict(Counter(q["task_type"] for q in candidates)),
        excluded_source_count=len(inv["source_ids"]),
        max_total_tokens=max((r["total_tokens"] for r in public["rows"]), default=0),
        rejection_counts=rejected,
        exposure_file_count=len(inv["files"]),
        source_id_overlap_count=id_overlap,
        prose_shingle_overlap_count=shingle_overlap,
        independent_cohort_verified=independent and evaluation["roles_sealed_before_label_access"],
        cohort_ok=independent and len(public["rows"]) == 900,
        preregistered_protocol=protocol(),
        rows=public["rows"],
        per_unit_rows=public["rows"],
    )
