"""REQ-REPORT-9738-BLIND/TOKENS/PROTOCOL: freeze identities before outcomes.

Recorded exposure is an exclusion authority, not evidence about model pretraining
or undocumented access. Annotation strings are not decoded during public selection.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any
import unicodedata

Json = dict[str, Any]
ROOT = Path(__file__).resolve().parents[3]
SIBLINGS = ("mistral-7B-instruct", "llama-2-7b-chat", "llama-2-13b-chat")
HISTORY = ("results/raw/experiment_7994_v693_development_cohort/public/roster.json",)
MODEL_SPECS = [dict(hf_id="unsloth/Qwen3.8-27B-GGUF", quantization="Q4_K_M")]
PUBLIC_FIELDS = re.compile(r'"(id|source_id|model|quality|response)"\s*:\s*("(?:\\.|[^"\\])*")')
EXPOSURE_FIELDS = re.compile(
    r'"(source_id|source_ids|known_source_ids|source_info|evidence_passage|source_bytes|normalized_contents|normalized_source_hash|source_hash|source_hashes)"\s*:\s*'
)


def progress(phase: str) -> None:
    """Flush completed boundaries so the operator can distinguish work from a stall."""
    print(f"[exp9738] {phase}", flush=True)


def hash_value(value: Any) -> str:
    """Bind semantic values with one deterministic serialization, including Unicode."""
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def reference(path: Path) -> Json:
    """Hash exact input bytes without loading a large GGUF into memory."""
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
    """Exclusive creation prevents a rerun from silently changing a sealed role."""
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if path.read_text() != blob:
            raise ValueError("immutable seal drift")
    else:
        with path.open("x") as stream:
            stream.write(blob)
            stream.flush()
            import os

            os.fsync(stream.fileno())
    return reference(path)


def shingles(value: str) -> set[tuple[str, ...]]:
    """Use Exp8084 normalization, retaining short nonempty sources as complete units."""
    words = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip().split()
    return {tuple(words[i : i + 5]) for i in range(max(1, len(words) - 4))} if words else set()


def sources(path: Path) -> list[Json]:
    """Only the source file is annotation free; response annotations need projection."""
    return [json.loads(line) for line in path.read_text().splitlines()]


def public_responses(path: Path) -> list[Json]:
    """Decode only whitelisted string fields, never the annotation array.

    Escaped quotes remain inside their JSON strings, so annotation text cannot
    impersonate a top-level field. No outcome or dataset split enters selection.
    """
    return [
        {m[1]: json.loads(m[2]) for m in PUBLIC_FIELDS.finditer(line)}
        for line in path.read_text().splitlines()
    ]


def passage(source: Json) -> str:
    """Compare evidence passages rather than shared instruction-template words."""
    info = source["source_info"]
    return (
        str(info["passages"])
        if isinstance(info, dict) and "passages" in info
        else json.dumps(info, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        if isinstance(info, dict)
        else str(info)
    )


def inventory(root: Path, catalog: list[Json]) -> Json:
    """Recover all recorded public exclusions without decoding historical targets."""
    paths = {root / p for p in HISTORY}
    issues: list[str] = []
    for n in (3669, 8084, 9097):
        found = set((root / "results").glob(f"experiment_{n}_*.json"))
        for base in (root / "results/raw").glob(f"experiment_{n}_*"):
            found.update(base.rglob("*.json"))
            found.update(base.rglob("*.jsonl"))
        if not found:
            issues.append(f"missing Exp{n} artifacts")
        paths.update(found)
    corpora = list((root / "data").glob("realistic_factual_corpus*.jsonl"))
    paths.update(corpora)
    if not corpora:
        issues.append("missing realistic factual corpora")
    ids: set[str] = set()
    texts: list[str] = []
    hashes: set[str] = set()
    refs = []
    heartbeat = time.monotonic()
    for path in sorted(paths):
        if not path.exists():
            issues.append(f"missing {path}")
            continue
        refs.append(reference(path))
        blob = path.read_text()
        for match in EXPOSURE_FIELDS.finditer(blob):
            try:
                value, _ = json.JSONDecoder().raw_decode(blob[match.end() :])
                key = match[1]
                if key in ("source_id", "source_ids", "known_source_ids"):
                    ids.update(str(x) for x in (value if isinstance(value, list) else [value]))
                elif key in ("source_bytes", "normalized_contents"):
                    texts.extend(
                        bytes.fromhex(x).decode()
                        for x in (value.values() if isinstance(value, dict) else [value])
                    )
                elif key in ("source_hash", "source_hashes", "normalized_source_hash"):
                    hashes.update(
                        str(x).removeprefix("sha256:")
                        for x in (value if isinstance(value, list) else [value])
                    )
                else:
                    texts.append(passage(dict(source_info=value)))
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                issues.append(f"{path}:{match[1]}:{type(error).__name__}")
        if time.monotonic() - heartbeat >= 60:
            progress(f"exclusion scanning {path}")
            heartbeat = time.monotonic()
    for source in catalog:
        info = source["source_info"]
        if hash_value(info) in hashes:
            ids.add(source["source_id"])
        if source["source_id"] in ids:
            texts.append(passage(source))
    tokens = set().union(*(shingles(text) for text in texts))
    return dict(
        source_ids=sorted(ids),
        shingles=sorted(tokens),
        files=refs,
        issues=issues,
        limitations=[
            "unrecorded access and model pretraining are unknown",
            "missing historical transitive references are not reconstructed",
        ],
    )


def lengths(model: Any, prompt: str, answer: str) -> Json:
    """Measure literal complete text; independently measure the complete answer."""
    total = model.tokenize(
        ("Question:\n" + prompt + "\nAnswer:\n" + answer).encode(), add_bos=False, special=False
    )
    response = model.tokenize(answer.encode(), add_bos=False, special=False)
    return dict(total_tokens=len(total), answer_tokens=len(response))


def eligible(
    catalog: list[Json], responses: list[Json], inv: Json, model: Any
) -> tuple[list[Json], Json]:
    """All sibling checks precede stable ordering, with no annotation-dependent choice."""
    groups: dict[str, list[Json]] = {}
    for row in responses:
        if row["model"] in SIBLINGS:
            groups.setdefault(row["source_id"], []).append(row)
    excluded, overlap = set(inv["source_ids"]), set(map(tuple, inv["shingles"]))
    result, rejected = [], dict(exposure=0, siblings=0, tokens=0)
    heartbeat = time.monotonic()
    for source in catalog:
        sid = source["source_id"]
        if source["task_type"] != "QA":
            continue
        if sid in excluded or shingles(passage(source)) & overlap:
            rejected["exposure"] += 1
            continue
        siblings = groups.get(sid, [])
        if len(siblings) != 3 or {r["model"] for r in siblings if r["quality"] == "good"} != set(
            SIBLINGS
        ):
            rejected["siblings"] += 1
            continue
        measured = [dict(r, **lengths(model, source["prompt"], r["response"])) for r in siblings]
        if any(r["total_tokens"] > 1024 or r["answer_tokens"] < 2 for r in measured):
            rejected["tokens"] += 1
            continue
        result.append(
            dict(
                source_id=sid,
                passages=passage(source),
                prompt=source["prompt"],
                responses=sorted(measured, key=lambda r: SIBLINGS.index(r["model"])),
            )
        )
        if time.monotonic() - heartbeat >= 60:
            progress(f"token filtering {len(result)} eligible")
            heartbeat = time.monotonic()
    return result, rejected


def partition(candidates: list[Json]) -> Json:
    """Freeze the first300 identities; outcomes cannot affect either permutation."""
    ordered = sorted(
        candidates,
        key=lambda x: hashlib.sha256(("v823-ragtruth-qa|" + x["source_id"]).encode()).hexdigest(),
    )[:300]
    online = sorted(
        (x["source_id"] for x in ordered),
        key=lambda s: hashlib.sha256(("v823-ragtruth-online|" + s).encode()).hexdigest(),
    )
    online_roles = {
        sid: (
            "TRAIN100"
            if i < 100
            else f"STREAM{(i - 100) // 5 + 1:02d}"
            if i < 150
            else "CAL50"
            if i < 200
            else "TEST100"
        )
        for i, sid in enumerate(online)
    }
    questions, rows = [], []
    for i, item in enumerate(ordered):
        role = "TRAIN150" if i < 150 else "CAL50" if i < 200 else "TEST100"
        question = dict(
            source_id=item["source_id"],
            passages=item["passages"],
            prompt=item["prompt"],
            order=i,
            static_role=role,
            online_role=online_roles[item["source_id"]],
        )
        questions.append(question)
        for response in item["responses"]:
            rows.append(
                dict(
                    unit_id="ragtruth:" + response["id"],
                    qid=item["source_id"],
                    response_id=response["id"],
                    sibling=response["model"],
                    question=item["prompt"],
                    answer_text=response["response"],
                    total_tokens=response["total_tokens"],
                    answer_tokens=response["answer_tokens"],
                    static_role=role,
                    online_role=question["online_role"],
                    order=i,
                )
            )
    return dict(candidates=ordered, questions=questions, rows=rows)


def disjoint(questions: list[Json]) -> bool:
    """Reject a duplicated passage instead of choosing a replacement after sealing."""
    seen: set[tuple[str, ...]] = set()
    for question in questions:
        tokens = shingles(question["passages"])
        if tokens & seen:
            return False
        seen.update(tokens)
    return True


def protocol() -> Json:
    """Freeze prospective comparisons before evaluator labels can influence them."""
    static = dict(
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
            ),
        ),
        donor_labels="sorted whole TRAIN qids cyclic successor, siblings fixed, never CAL/TEST",
        feature_names=[
            "log1p_answer_length",
            "mean_nll",
            "mean_entropy",
            "max_entropy",
            "mean_marginal_energy",
            "mean_absolute_spill",
            "no_adjacent_pair",
        ],
        binary_energy="E(0)=0; E(1)=-theta.phi; p(error)=sigmoid(theta.phi)",
        fit=dict(
            objective="mean binary logloss + .005*sum(nonintercept theta^2)",
            transform="TRAIN-only mean/std ddof0, constant scale1",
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
        bootstrap_seed=9738,
        acceptance=dict(
            bootstrap_draws=10000,
            sampling_unit="TEST100 qid with all3 siblings",
            tail=0.05 / 2,
            brier_improvement="control minus raw_energy",
            require_both_lower_bounds_gt=0,
            no_accepted_risk_increase=True,
            accepted_risk="hallucination fraction at fixed calibrated p(error)<=0.1",
            risk_comparison="raw_energy TEST risk <= each matched control TEST risk",
        ),
        selection="fit TRAIN150 only; tune/calibrate CAL50 only; evaluate TEST100 once",
        prior_panel="V776 exposed development; no independent evidence or retargeting",
    )
    online = dict(
        order="SHA256(v823-ragtruth-online|source_id)",
        init=100,
        streams=[5] * 10,
        guard=50,
        retention=100,
        primary="raw_energy",
        controls=["probability_length", "raw_energy_donor"],
        seed=9738,
        release="predict all3 siblings before each qid label release",
        updates="TRAIN100 init then released STREAM labels only; guard/retention never train",
        evaluation="fixed guard and retention after each block; no TEST-based selection",
    )
    return dict(
        static=static,
        online=online,
        static_hash=hash_value(static),
        online_hash=hash_value(online),
        generated_tokens=0,
    )


def evaluator(path: Path, public: Json, seal: Json) -> Json:
    """Open annotations only after authenticating every persisted public seal."""
    for key in (
        "public_roster_reference",
        "shard_a_roster_reference",
        "shard_b_roster_reference",
        "protocol_reference",
    ):
        assert reference(Path(seal[key]["path"])) == seal[key], "unsealed public authority"
    wanted = {r["response_id"] for r in public["rows"]}
    labels = {
        row["id"]: int(len(row["labels"]) > 0) for row in sources(path) if row["id"] in wanted
    }
    assert set(labels) == wanted, "missing evaluator labels"
    balance = []
    for axis, roles in [
        ("static_role", ("TRAIN150", "CAL50", "TEST100")),
        ("online_role", ("TRAIN100", "CAL50", "TEST100")),
    ]:
        for role in roles:
            values = [labels[r["response_id"]] for r in public["rows"] if r[axis] == role]
            positives = sum(values)
            balance.append(
                dict(
                    axis=axis,
                    role=role,
                    responses=len(values),
                    positive=positives,
                    negative=len(values) - positives,
                    passed=min(positives, len(values) - positives) >= 0.15 * len(values),
                )
            )
    return dict(
        labels=labels,
        balance=balance,
        balance_passed=all(r["passed"] for r in balance),
        public_seal_hash=hash_value(seal),
        label_definition="int(len(labels)>0)",
    )


def load_tokenizer(**kwargs: Any) -> Any:
    """Use the embedded vocabulary so a surrogate tokenizer cannot qualify lengths."""
    from llama_cpp import Llama

    return Llama(**kwargs)


def build(
    root: Path, raw: Path, model_path: Path, factory: Callable[..., Any] = load_tokenizer
) -> Json:
    """Seal full public authority before any evaluator access, including on nulls."""
    began = time.monotonic()
    source_path, response_path = (
        root / "data/ragtruth/source_info.jsonl",
        root / "data/ragtruth/response.jsonl",
    )
    inputs = [reference(source_path), reference(response_path)]
    catalog, responses = sources(source_path), public_responses(response_path)
    progress("exclusion_scan_before")
    inv = inventory(root, catalog)
    inv_ref = seal_file(raw / "exposure_inventory.json", inv)
    progress(f"exclusion_scan_after excluded_ids={len(inv['source_ids'])}")
    scan_s = time.monotonic() - began
    model_ref = reference(model_path)
    start = time.monotonic()
    progress("tokenizer_load_before vocab_only=True n_gpu_layers=0")
    model = factory(model_path=str(model_path), vocab_only=True, n_gpu_layers=0, verbose=False)
    progress("tokenizer_load_after")
    load_s = time.monotonic() - start
    start = time.monotonic()
    try:
        candidates, rejected = eligible(catalog, responses, inv, model)
    finally:
        model.close()
    public = partition(candidates)
    independent = (
        len(public["questions"]) == 300 and disjoint(public["questions"]) and not inv["issues"]
    )
    seal = dict(
        public_roster_reference=seal_file(raw / "public_roster.json", public),
        shard_a_roster_reference=seal_file(raw / "shard_a.json", dict(rows=public["rows"][:450])),
        shard_b_roster_reference=seal_file(raw / "shard_b.json", dict(rows=public["rows"][450:])),
        protocol_reference=seal_file(raw / "protocol.json", protocol()),
        inputs=inputs,
        inventory_reference=inv_ref,
        model_reference=model_ref,
        role_hash=hash_value(public["questions"]),
    )
    seal_ref = seal_file(raw / "seal.json", seal)
    progress(f"public_roles_sealed qids={len(public['questions'])} independent={independent}")
    evaluation = (
        evaluator(response_path, public, seal)
        if independent
        else dict(
            labels={},
            balance=[],
            balance_passed=False,
            skipped="independent300 precondition failed",
        )
    )
    labels_ref = seal_file(raw / "evaluator_labels.json", evaluation)
    progress("evaluator_phase_after")
    return dict(
        **seal,
        seal_reference=seal_ref,
        evaluator_label_reference=labels_ref,
        preregistered_protocol=protocol(),
        question_count=len(public["questions"]),
        response_count=len(public["rows"]),
        eligible_count=len(candidates),
        max_total_tokens=max((r["total_tokens"] for r in public["rows"]), default=0),
        excluded_source_count=len(inv["source_ids"]),
        rejection_counts=rejected,
        independent_cohort_verified=independent,
        cohort_ok=independent and evaluation["balance_passed"],
        class_balance=evaluation["balance"],
        provenance_issues=inv["issues"],
        rows=public["rows"],
        per_unit_rows=public["rows"],
        phase_timings_s=dict(
            exclusion_scan_s=scan_s,
            tokenizer_load_s=load_s,
            token_filter_and_seal_s=time.monotonic() - start,
        ),
        tokenizer=dict(
            vocab_only=True,
            n_gpu_layers=0,
            add_bos=False,
            special=False,
            truncation=False,
            chat_template=False,
            generated_tokens=0,
        ),
    )


def replay(work: Json) -> bool:
    """Authenticate the seal and recompute roles, counts and class decisions cold."""
    try:
        for key in (
            "public_roster_reference",
            "shard_a_roster_reference",
            "shard_b_roster_reference",
            "evaluator_label_reference",
            "protocol_reference",
            "seal_reference",
            "inventory_reference",
        ):
            if reference(Path(work[key]["path"])) != work[key]:
                return False
        seal = json.loads(Path(work["seal_reference"]["path"]).read_text())
        if any(work[key] != value for key, value in seal.items()):
            return False
        public = json.loads(Path(work["public_roster_reference"]["path"]).read_text())
        evaluation = json.loads(Path(work["evaluator_label_reference"]["path"]).read_text())
        return (
            public == partition(public["candidates"])
            and seal["role_hash"] == hash_value(public["questions"])
            and json.loads(Path(work["protocol_reference"]["path"]).read_text()) == protocol()
            and json.loads(Path(work["shard_a_roster_reference"]["path"]).read_text())["rows"]
            == public["rows"][:450]
            and json.loads(Path(work["shard_b_roster_reference"]["path"]).read_text())["rows"]
            == public["rows"][450:]
            and work["max_total_tokens"]
            == max((r["total_tokens"] for r in public["rows"]), default=0)
            and all(r["total_tokens"] <= 1024 and r["answer_tokens"] >= 2 for r in public["rows"])
            and work["question_count"] == len(public["questions"])
            and work["response_count"] == len(public["rows"])
            and work["rows"] == public["rows"]
            and work["preregistered_protocol"] == protocol()
            and work["cohort_ok"]
            == (work["independent_cohort_verified"] and evaluation["balance_passed"])
        )
    except (OSError, ValueError, KeyError):
        return False
