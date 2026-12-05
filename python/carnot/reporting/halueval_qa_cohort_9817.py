"""Seal a third-domain authority without evaluating detector performance.

The labelled source necessarily supplies response text. Only the selected text
and ID-derived strata enter selection; evaluator outcomes are derived after the
public seal. This is procedural blinding, not cryptographic label secrecy.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import mmap
from collections.abc import Iterator
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any
import unicodedata

from carnot.reporting import halueval_general_cohort_9763 as g

Json = dict[str, Any]
ROOT = g.ROOT
JSON_STRING = re.compile(rb'"[^"\\]*(?:\\.[^"\\]*)*"\s*(:\s*)?')
ID_NUMBER = re.compile(rb"-?\d+|\[[\d,\s]*\]")
OBJECT_END = re.compile(rb"\s*\}")
STRUCTURAL = re.compile(rb"[{}\[\]]")
SEED = 9817
SOURCE = (
    Path.home()
    / ".cache/huggingface/hub/datasets--pminervini--HaluEval/blobs/1b7118e6dcc3881e5fc87b77b48d9334f0a24d51073ea9dc05baf5a74814580f"
)
SOURCE_SHA256 = "sha256:1b7118e6dcc3881e5fc87b77b48d9334f0a24d51073ea9dc05baf5a74814580f"
MODEL, MODEL_SHA256 = g.MODEL, g.MODEL_SHA256
DIALOGUE = ROOT / "results/experiment_9804_v828_halueval_dialogue_cohort_authority.json"
DIALOGUE_SHA256 = "sha256:0197fbdeccca2614899da9be4fdc6c0684eaf26f44c29619ac48aa31544bf341"
PUBLIC_COLUMNS = ["knowledge", "question", "right_answer", "hallucinated_answer"]
ROW_FIELDS = set(
    [
        "item_id",
        "source_row_id",
        "knowledge",
        "question",
        "response",
        "tokens_cond",
        "tokens_uncond",
        "total_tokens_cond",
        "total_tokens_uncond",
        "answer_start",
        "answer_end",
        "answer_start_uncond",
        "answer_end_uncond",
        "answer_token_count",
        "static_role",
        "shard",
        "selection_order",
    ]
)


def progress(phase: str) -> None:
    """Keep long metadata scans visible without exposing response text or labels."""
    print(f"[exp9817] {phase}", flush=True)


def identity(row_id: str) -> str:
    """Namespacing avoids confusing unrelated datasets' local row counters."""
    return "halueval/qa:" + row_id


def polarity(row_id: str) -> int:
    """The fixed ID bit selects one column before any response is inspected."""
    return hashlib.sha256(f"{SEED}:{row_id}".encode()).digest()[0] % 2


def public_rows(source: Path) -> list[Json]:
    """Discard the unused response and column provenance before public selection."""
    rows = g.read_columns(source, PUBLIC_COLUMNS)
    return [
        dict(
            ID=str(i),
            knowledge=r["knowledge"],
            question=r["question"],
            response=r[PUBLIC_COLUMNS[2 + polarity(str(i))]],
        )
        for i, r in enumerate(rows)
    ]


def historical_files(root: Path) -> list[Path]:
    """Include prior general authorities and raw shards; omit only our own run."""
    paths = set()
    heartbeat = time.monotonic()
    for base in ("data", "results"):
        for directory, dirs, names in os.walk(root / base):
            dirs[:] = sorted(
                d
                for d in dirs
                if (base == "data" or d not in g.SKIP_DIRS) and "experiment_9817" not in d
            )
            for name in names:
                path = Path(directory) / name
                if (
                    "experiment_9817" not in name
                    and name != "evaluator_labels.json"
                    and path.suffix in {".json", ".jsonl", ".parquet", ".csv", ".tsv"}
                    and (
                        base == "data"
                        or (Path(directory) == root / "results" and name.startswith("experiment_"))
                        or any(
                            t in name.casefold()
                            for t in (
                                "corpus",
                                "manifest",
                                "roster",
                                "exposure",
                                "cohort",
                                "authority",
                                "shard_",
                            )
                        )
                    )
                ):
                    paths.add(path)
            if time.monotonic() - heartbeat >= 60:
                progress(f"discovery heartbeat {directory}")
                heartbeat = time.monotonic()
    return sorted(paths)


def is_qa(text: str) -> bool:
    """Only declared QA provenance qualifies a bare local identity."""
    return {"halueval", "qa"} <= set(re.findall("[a-z]+", text.casefold()))


def string_values(data: bytes | mmap.mmap) -> Iterator[tuple[str, Any]]:
    """Stream JSON values while preserving the exact containing field of receipts."""
    field = ""
    waiting = False
    tracking = False
    containers: list[tuple[bytes, str, int]] = []
    previous_end = 0
    for match in JSON_STRING.finditer(data):
        gap = data[previous_end : match.start()] if tracking else b""
        for structural in STRUCTURAL.finditer(gap):
            char = structural.group(0)
            if char in {b"{", b"["}:
                context = (
                    field
                    if waiting
                    else containers[-1][1]
                    if containers and containers[-1][0] == b"["
                    else ""
                )
                containers.append((char, context, previous_end + structural.start()))
            elif containers:
                containers.pop()
                if not containers:
                    tracking = False
            waiting = False
        previous_end = match.end()
        token = match.group(0)
        if match.group(1):
            field = json.loads(token[: token.rfind(b'"') + 1]).casefold()
            if field == "files":
                tracking = True
            waiting = True
            if field in g.ID_FIELDS or field.endswith(("_id", "_ids")):
                number = ID_NUMBER.match(data, match.end())
                if number:
                    yield field, json.loads(number.group(0))
        else:
            try:
                value = json.loads(token)
            except ValueError:
                value = token.strip().strip(b'"').decode(errors="replace")
            if containers and containers[-1][1] == "files" and field in {"path", "sha256"}:
                closing = OBJECT_END.match(data, match.end())
                if closing:
                    try:
                        ref = json.loads(data[containers[-1][2] : closing.end()])
                    except ValueError:
                        ref = {}
                    if set(ref) == {"path", "sha256"}:
                        yield "files_reference", ref
            yield field, value
            waiting = False


def json_values(path: Path) -> Iterator[tuple[str, Any]]:
    """Walk mapped string values without constructing numeric tensor arrays."""
    with path.open("rb") as stream:
        if path.stat().st_size == 0:
            return
        with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            if mapped[:256].lstrip()[:1] not in {b"{", b"[", b'"'}:
                yield "", g.decode_document(mapped[:].decode(errors="replace"))
                return
            yield from string_values(mapped)


def inventory(root: Path, candidates: list[Json]) -> Json:
    """Index candidate shingles and stream prior prose, including legacy snapshots."""
    index: dict[str, set[str]] = {}
    ids = {str(r["ID"]) for r in candidates}
    for row in candidates:
        for key in ("knowledge", "question", "response"):
            for shingle in g.shingles(row[key]):
                index.setdefault(shingle, set()).add(str(row["ID"]))
    first_words = {tuple(shingle.split(" ")[:3]) for shingle in index}
    id_hits: set[str] = set()
    prose_hits: set[str] = set()
    files: list[Json] = []
    pending = historical_files(root)
    seen: set[str] = set()
    parsed: set[tuple[str, bool]] = set()
    seen_prose: set[bytes] = set()
    heartbeat = time.monotonic()
    counters = dict(prose_values=0, unique_prose_values=0, parsed_contents=0)
    references: dict[Path, Json] = {}

    def reference(path: Path) -> Json:
        if path not in references:
            references[path] = g.reference(path)
        return references[path]

    def visit(value: Any, field: str = "", same: bool = False) -> None:
        nonlocal heartbeat
        if time.monotonic() - heartbeat >= 60:
            progress(f"inventory heartbeat files={len(files)} values={counters['prose_values']}")
            heartbeat = time.monotonic()
        if isinstance(value, dict):
            if set(value) == {"line", "path", "executed", "excluded"}:
                return
            same = (
                same
                or any(
                    isinstance(v, str) and is_qa(v)
                    for k, v in value.items()
                    if k
                    in {
                        "source_name",
                        "source_path",
                        "dataset",
                        "dataset_name",
                        "corpus",
                        "source_corpus",
                    }
                )
                or (
                    "halueval" in str(value.get("dataset", "")).casefold()
                    and value.get("config") == "qa"
                )
            )
            if field in {"files", "files_reference"} and set(value) == {"path", "sha256"}:
                referenced = Path(value["path"])
                referenced = referenced if referenced.is_absolute() else root / referenced
                if (
                    referenced.suffix in {".json", ".jsonl", ".parquet", ".csv", ".tsv"}
                    and any(
                        referenced.resolve().is_relative_to((root / base).resolve())
                        for base in ("data", "results")
                    )
                    and referenced.name != "evaluator_labels.json"
                    and "experiment_9817" not in str(referenced)
                ):
                    if reference(referenced)["sha256"] != value["sha256"]:
                        raise ValueError("historical reference mismatch")
                    pending.append(referenced)
            for key, child in value.items():
                if key != "shingles":
                    visit(
                        child,
                        field
                        if field in {"source_bytes", "normalized_contents"}
                        else key.casefold(),
                        same,
                    )
        elif isinstance(value, list):
            if (
                field not in g.ID_FIELDS
                and not field.endswith(("_id", "_ids"))
                and all(isinstance(v, (int, float, type(None))) for v in value)
            ):
                return
            for child in value:
                visit(child, field, same)
        elif isinstance(value, (str, int)):
            text = str(value)
            if field in g.ID_FIELDS or field.endswith(("_id", "_ids")):
                if text.startswith("halueval/qa:") and text.split(":", 1)[1] in ids:
                    id_hits.add(text.split(":", 1)[1])
                elif same and text in ids:
                    id_hits.add(text)
            if isinstance(value, str):
                if field in {"source_bytes", "normalized_contents"}:
                    try:
                        value = bytes.fromhex(value).decode(errors="replace")
                    except ValueError:
                        pass
                    visit(g.decode_document(value), same=same)
                    return
                if re.match(r'\s*(?:\{\s*"|\[\s*(?:\{|"|\[|[-\d]|true|false|null))', value):
                    nested_same = same or is_qa(value)
                    for child_field, child in string_values(value.encode()):
                        visit(child, child_field, nested_same)
                    return
                if len(value) < 23 or not re.search(r"\W", value):
                    return
                counters["prose_values"] += 1
                digest = hashlib.sha256(value.encode()).digest()
                if digest not in seen_prose:
                    seen_prose.add(digest)
                    counters["unique_prose_values"] += 1
                    words = re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())
                    for offset in range(len(words) - 11):
                        if tuple(words[offset : offset + 3]) in first_words:
                            prose_hits.update(index.get(" ".join(words[offset : offset + 12]), ()))

    while pending:
        path = pending.pop()
        name = str(path.resolve())
        if name in seen or path.name == "evaluator_labels.json" or "experiment_9817" in name:
            continue
        seen.add(name)
        ref = reference(path)
        files.append(ref)
        content_identity = (ref["sha256"], is_qa(str(path)))
        if content_identity in parsed:
            continue
        parsed.add(content_identity)
        counters["parsed_contents"] += 1
        if path.suffix in {".json", ".jsonl"}:
            local_ids: list[tuple[str, Any]] = []
            tags: set[str] = set()
            same = content_identity[1]
            for field, value in json_values(path):
                if field in {
                    "source_name",
                    "source_path",
                    "dataset",
                    "dataset_name",
                    "corpus",
                    "source_corpus",
                    "config",
                }:
                    tags.update(re.findall("[a-z]+", str(value).casefold()))
                    same = same or {"halueval", "qa"} <= tags
                if field in g.ID_FIELDS or field.endswith(("_id", "_ids")):
                    local_ids.append((field, value))
                visit(value, field, content_identity[1])
            for field, value in local_ids:
                visit(value, field, same)
        else:
            for doc in g.documents(path):
                visit(doc, same=content_identity[1])
    return dict(
        files=sorted(files, key=lambda r: r["path"]),
        id_overlap_ids=sorted(id_hits),
        prose_overlap_ids=sorted(prose_hits),
        shingle_words=12,
        normalization="NFKC/casefold/Unicode words within each prose body",
        identity_policy="halueval/qa:<zero-based parquet row>; local IDs require QA provenance; mapped files conservatively qualify all local IDs when QA metadata is declared",
        scan_profile=dict(
            algorithm="mapped JSON string stream + candidate 12-word index + content/prose deduplication",
            **counters,
        ),
        limitations=[
            "Unrecorded access and model pretraining are unknown; preserved snapshots are noncanonical."
        ],
    )


def token_lengths(model: Any, row: Json) -> Json:
    """Keep literal prompts while excluding the terminal newline from answer logits."""
    measured: Json = {}
    suffixes = []
    newline = model.tokenize(b"\n", add_bos=False, special=False)
    for name, prefix in [
        (
            "cond",
            f"Knowledge: {row['knowledge']}\nQuestion: {row['question']}\nAssistant:",
        ),
        ("uncond", "Assistant:"),
    ]:
        start = model.tokenize(prefix.encode(), add_bos=False, special=False)
        tokens = model.tokenize(
            (prefix + " " + row["response"] + "\n").encode(), add_bos=False, special=False
        )
        if not newline or tokens[: len(start)] != start or tokens[-len(newline) :] != newline:
            raise ValueError("response token boundary merged")
        end = len(tokens) - len(newline)
        measured.update(
            {
                f"tokens_{name}": tokens,
                f"total_tokens_{name}": len(tokens),
                "answer_start" + ("_uncond" if name == "uncond" else ""): len(start),
                "answer_end" + ("_uncond" if name == "uncond" else ""): end,
            }
        )
        suffixes.append(tokens[len(start) : end])
    if suffixes[0] != suffixes[1]:
        raise ValueError("response token boundary mismatch")
    measured["answer_token_count"] = len(suffixes[0])
    return measured


def eligible(rows: list[Json], inv: Json, model: Any) -> tuple[list[Json], Json]:
    """Exposure, text and length checks cannot consult evaluator outcomes."""
    blocked = set(inv["id_overlap_ids"]) | set(inv["prose_overlap_ids"])
    seen: set[str] = set()
    seen_prose: set[str] = set()
    clean: list[Json] = []
    rejected = dict(exposure=0, duplicate=0, tokens=0)
    heartbeat = time.monotonic()
    for row in sorted(
        rows, key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['ID']}".encode()).hexdigest()
    ):
        sid = str(row["ID"])
        query = " ".join(unicodedata.normalize("NFKC", row["question"]).casefold().split())
        prose = set().union(*(g.shingles(row[k]) for k in ("knowledge", "question", "response")))
        if sid in blocked:
            rejected["exposure"] += 1
        elif sid in seen or query in seen or prose & seen_prose:
            rejected["duplicate"] += 1
        else:
            try:
                measured = token_lengths(model, row)
            except ValueError:
                rejected["tokens"] += 1
                continue
            if (
                not row["response"].strip()
                or measured["answer_token_count"] < 1
                or max(measured["total_tokens_cond"], measured["total_tokens_uncond"]) > 512
            ):
                rejected["tokens"] += 1
            else:
                clean.append(
                    dict(
                        item_id=identity(sid),
                        source_row_id=sid,
                        **{k: row[k] for k in ("knowledge", "question", "response")},
                        **measured,
                    )
                )
                seen.update([sid, query])
                seen_prose.update(prose)
        if time.monotonic() - heartbeat >= 60:
            progress(f"tokenization heartbeat clean={len(clean)}")
            heartbeat = time.monotonic()
    return clean, rejected


def partition(candidates: list[Json]) -> list[Json]:
    """Balance fixed hash strata without observing correctness outcomes."""
    pools = [
        sorted(
            (r for r in candidates if polarity(r["source_row_id"]) == bit),
            key=lambda r: (
                hashlib.sha256(f"{SEED}:rank:{r['source_row_id']}".encode()).hexdigest(),
                r["item_id"],
            ),
        )[:450]
        for bit in (0, 1)
    ]
    if any(len(pool) != 450 for pool in pools):
        raise ValueError("need 450 eligible rows per ID-derived stratum")
    selected = [row for pair in zip(*pools, strict=True) for row in pair]
    return [
        dict(
            r,
            static_role="TRAIN450" if i < 450 else "CAL150" if i < 600 else "TEST300",
            shard="abc"[i // 300],
            selection_order=i,
        )
        for i, r in enumerate(selected)
    ]


def protocol() -> Json:
    """Freeze fair comparisons and shift diagnostics without claiming a certificate."""
    p = g.protocol()
    p["templates"] = dict(
        conditional="Knowledge: {knowledge}\nQuestion: {question}\nAssistant: {response}\n",
        unconditional="Assistant: {response}\n",
        add_bos=False,
        special=False,
        answer_range="leading response space through response; exclude terminal newline; reject merged boundaries",
    )
    p["selection"] = dict(
        seed=SEED,
        identity="halueval/qa:<zero-based parquet row>",
        polarity='SHA256(UTF8("9817:"+row_id)).digest()[0] % 2; one selected response only',
        rank='SHA256(UTF8("9817:rank:"+row_id)); ascending hex; first450 per fixed stratum, interleaved',
        roles="first450 TRAIN; next150 CAL; last300 TEST; shards successive300",
        labels="derive only after authenticated public seal; no evaluator vault inspection",
    )
    p["bootstrap"].update(seed=SEED, unit="independent QA TEST300 row")
    p["scrc"] = dict(
        paper="https://arxiv.org/abs/2512.12844",
        calibration_role="CAL150 only",
        alpha=[0.1, 0.2, 0.4],
        delta=0.05,
        thresholds="j/100, j=0..100",
        certification="accepted-risk Hoeffding upper bound with 101-grid union correction; empty accepted set uncertifiable",
    )
    p["cross_dataset_transfer"] = dict(
        source="V829 HaluEval/dialogue",
        target="V830 HaluEval/qa",
        source_cohort_authority_sha256=DIALOGUE_SHA256,
        contrast="frozen dialogue TRAIN450 transform/coefficients and CAL150 temperature/threshold vs QA TRAIN450 fit and CAL150 calibration; same unopened TEST300",
        metrics=["AUROC", "Brier", "accepted coverage", "accepted hallucination risk"],
        paper="https://arxiv.org/abs/2606.29054v2",
        target_certificate_claimed=False,
        loss="binary selected-response hallucination, M=1",
        targets=[0.1, 0.2, 0.4],
        delta=0.05,
        feasibility="minimum abstention=max(0,(mu-alpha)/(1-alpha)); report CAL estimate and uncertainty separately",
        certification="CAL150 only: thresholds j/100 for j=0..100; Hoeffding upper risk=min(1,empirical accepted risk+sqrt(log(101/0.05)/(2*n_accepted))); empty accepted set uncertifiable",
        shift="source calibration is not exchangeable target calibration; report frozen transfer risk violations without claiming target certification",
        monitor="full feedback only after sealed block predictions; anytime Hoeffding union delta_t=.05/(t*(t+1)); target labels never tune prior thresholds",
        bootstrap="paired TEST300 draws shared across frozen-transfer and target-fit arms; no TEST tuning",
    )
    p["online"]["prior"] = (
        "frozen V829/dialogue TRAIN-only coefficients; all dialogue TEST access is historical development"
    )
    p["online"]["stream"] = (
        "TRAIN450 only, blocks of30 ordered by answer_token_count then selection_order"
    )
    return p


def content(value: Json) -> Json:
    """Execution receipts accompany immutable scientific content without changing it."""
    return {
        k: v
        for k, v in value.items()
        if k not in {"gate_policy", "runner_identity", "phase_timings_s"}
    }


def verify_seal(seal_ref: Json) -> Json:
    """Reconstruct role assignments and token slices instead of trusting rewritten hashes."""
    seal = g.read_reference(seal_ref)
    if content(g.read_reference(seal["protocol_reference"])) != protocol():
        raise ValueError("protocol drift")
    rows = g.read_reference(seal["public_roster_reference"])["rows"]
    candidates = [
        {k: v for k, v in r.items() if k not in {"static_role", "shard", "selection_order"}}
        for r in rows
    ]
    if (
        any(set(r) != ROW_FIELDS for r in rows)
        or len(rows) != 900
        or len({r["source_row_id"] for r in rows}) != 900
        or rows != partition(candidates)
    ):
        raise ValueError("public roster drift")
    for row in rows:
        a, b = row["answer_start"], row["answer_end"]
        x, y = row["answer_start_uncond"], row["answer_end_uncond"]
        if not (
            row["item_id"] == identity(row["source_row_id"])
            and 0 < a < b < len(row["tokens_cond"]) == row["total_tokens_cond"] <= 512
            and 0 < x < y < len(row["tokens_uncond"]) == row["total_tokens_uncond"] <= 512
            and b - a == y - x == row["answer_token_count"] >= 1
            and row["tokens_cond"][a:b] == row["tokens_uncond"][x:y]
        ):
            raise ValueError("roster token drift")
    for shard in "abc":
        if g.read_reference(seal[f"shard_{shard}_reference"])["rows"] != [
            r for r in rows if r["shard"] == shard
        ]:
            raise ValueError("shard drift")
    return dict(item_count=900, rows=rows)


def evaluator_rows(rows: list[Json], seal: Json) -> list[Json]:
    """Only an authenticated public seal authorizes deriving evaluator outcomes."""
    verify_seal(seal)
    return [dict(item_id=r["item_id"], label=polarity(r["source_row_id"])) for r in rows]


def reductions(rows: list[Json]) -> Json:
    """Recompute headline counts from sealed rows so summaries cannot drift."""
    return dict(
        item_count=len(rows),
        max_total_tokens=max(max(r["total_tokens_cond"], r["total_tokens_uncond"]) for r in rows),
        source_id_overlap_count=0,
        prose_shingle_overlap_count=0,
        role_counts=dict(Counter(r["static_role"] for r in rows)),
        rows=[
            dict(
                unit_id=r["item_id"],
                total_tokens_cond=r["total_tokens_cond"],
                total_tokens_uncond=r["total_tokens_uncond"],
                answer_token_count=r["answer_token_count"],
            )
            for r in rows
        ],
        per_unit_rows=[
            dict(
                unit_id=r["item_id"],
                static_role=r["static_role"],
                shard=r["shard"],
                answer_token_count=r["answer_token_count"],
            )
            for r in rows
        ],
    )


def build(root: Path, raw: Path, source: Path, model_path: Path, factory: Any = None) -> Json:
    """Durably publish roles before deriving labels; never reopen the evaluator vault."""
    began = time.monotonic()
    phases: Json = {}
    runner = dict(
        pid=os.getpid(), hostname=platform.node(), python=sys.version, executable=sys.executable
    )

    def emit(name: str, value: Json) -> Json:
        return g.write_json(
            raw / name,
            dict(
                value,
                gate_policy="current_milestone_only_v1",
                runner_identity=runner,
                phase_timings_s=dict(phases),
            ),
        )

    progress("authenticate_before")
    source_ref, model_ref = g.reference(source), g.reference(model_path)
    if source_ref["sha256"] != SOURCE_SHA256 or model_ref["sha256"] != MODEL_SHA256:
        raise ValueError("source/tokenizer authentication failed")
    dialogue_ref = g.reference(DIALOGUE)
    if dialogue_ref["sha256"] != DIALOGUE_SHA256:
        raise ValueError("dialogue authority authentication failed")
    phases["authentication"] = time.monotonic() - began
    progress("authenticate_after public_projection_before")
    rows = public_rows(source)
    progress(f"public_projection_after rows={len(rows)} exposure_before")
    inv = inventory(root, rows)
    phases["exposure_scan"] = time.monotonic() - began
    inv_ref = emit("exposure_inventory.json", inv)
    progress(f"exposure_after files={len(inv['files'])} tokenizer_metadata_before")
    model = g.load_tokenizer(model_path, factory)
    progress("tokenizer_metadata_after filtering_before")
    try:
        clean, rejected = eligible(rows, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    selected_ids = {r["source_row_id"] for r in selected}
    assert not selected_ids.intersection(inv["id_overlap_ids"]), "source ID exposure"
    assert not selected_ids.intersection(inv["prose_overlap_ids"]), "prose shingle exposure"
    phases["tokenization"] = time.monotonic() - began
    progress(f"filtering_after eligible={len(clean)} public_seal_before")
    refs = dict(public_roster_reference=emit("public_roster.json", dict(rows=selected)))
    for shard in "abc":
        refs[f"shard_{shard}_reference"] = emit(
            f"shard_{shard}.json", dict(rows=[r for r in selected if r["shard"] == shard])
        )
    protocol_ref = emit("protocol.json", protocol())
    seal_ref = emit(
        "seal.json",
        dict(
            **refs,
            protocol_reference=protocol_ref,
            inventory_reference=inv_ref,
            source_reference=source_ref,
            model_reference=model_ref,
            dialogue_authority_reference=dialogue_ref,
            eligible_identity_checksum=g.hash_value(sorted(r["item_id"] for r in clean)),
            sealed_monotonic_ns=time.monotonic_ns(),
            seed=SEED,
        ),
    )
    verify_seal(seal_ref)
    phases["public_seal"] = time.monotonic() - began
    progress("public_seal_after evaluator_derivation_before")
    access_ns = time.monotonic_ns()
    labels = evaluator_rows(selected, seal_ref)
    label_ref = emit(
        "evaluator_labels.json",
        dict(
            rows=labels,
            public_seal_sha256=seal_ref["sha256"],
            label_access_monotonic_ns=access_ns,
            roles_sealed_before_label_access=True,
        ),
    )
    phases["evaluator_seal"] = time.monotonic() - began
    progress("evaluator_derivation_after vault_unopened")
    return dict(
        **refs,
        **reductions(selected),
        seal_reference=seal_ref,
        evaluator_labels_reference=label_ref,
        inventory_reference=inv_ref,
        source_reference=source_ref,
        model_reference=model_ref,
        dialogue_authority_reference=dialogue_ref,
        target_model=dict(
            reference=model_ref,
            role="gguf_tokenizer_metadata_only",
            inference_invoked=False,
            inference_weights_loaded=False,
        ),
        gate_policy="current_milestone_only_v1",
        runner_identity=runner,
        root=str(root.resolve()),
        roles_sealed_before_label_access=True,
        evaluator_labels_unopened=True,
        label_access_monotonic_ns=access_ns,
        eligible_candidate_count=len(clean),
        excluded_counts=rejected,
        historical_exposure_file_count=len(inv["files"]),
        preregistered_protocol=protocol(),
        phase_timings_s=phases,
    )


def verify_work(work: Json, factory: Any = None) -> bool:
    """Cold replay redoes exposure, exact tokenization and selection without opening labels."""
    progress("cold_replay_authenticate_before")
    for key, expected in [
        ("source_reference", SOURCE_SHA256),
        ("model_reference", MODEL_SHA256),
        ("dialogue_authority_reference", DIALOGUE_SHA256),
    ]:
        if work[key]["sha256"] != expected or g.reference(Path(work[key]["path"])) != work[key]:
            raise ValueError("work authentication failed")
    checked = verify_seal(work["seal_reference"])
    seal = g.read_reference(work["seal_reference"])
    for key in [
        "public_roster_reference",
        *[f"shard_{s}_reference" for s in "abc"],
        "source_reference",
        "model_reference",
        "inventory_reference",
        "dialogue_authority_reference",
    ]:
        if work[key] != seal[key]:
            raise ValueError("work authority drift")
    progress("cold_replay_authenticate_after exposure_before")
    rows = public_rows(Path(work["source_reference"]["path"]))
    inv = inventory(Path(work["root"]), rows)
    if inv != content(g.read_reference(work["inventory_reference"])):
        raise ValueError("inventory drift")
    progress("cold_replay_exposure_after tokenizer_before")
    model = g.load_tokenizer(Path(work["model_reference"]["path"]), factory)
    try:
        clean, rejected = eligible(rows, inv, model)
    finally:
        model.close()
    selected = partition(clean)
    if (
        selected != checked["rows"]
        or rejected != work["excluded_counts"]
        or g.hash_value(sorted(r["item_id"] for r in clean)) != seal["eligible_identity_checksum"]
        or any(work[k] != v for k, v in reductions(selected).items())
    ):
        raise ValueError("replayed work drift")
    label_payload = dict(
        gate_policy="current_milestone_only_v1",
        runner_identity=work["runner_identity"],
        phase_timings_s={
            k: work["phase_timings_s"][k]
            for k in ("authentication", "exposure_scan", "tokenization", "public_seal")
        },
        rows=evaluator_rows(selected, work["seal_reference"]),
        public_seal_sha256=work["seal_reference"]["sha256"],
        label_access_monotonic_ns=work["label_access_monotonic_ns"],
        roles_sealed_before_label_access=True,
    )
    import json

    blob = (json.dumps(label_payload, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode()
    if (
        work["label_access_monotonic_ns"] <= seal["sealed_monotonic_ns"]
        or work["evaluator_labels_reference"]["sha256"]
        != "sha256:" + hashlib.sha256(blob).hexdigest()
        or g.reference(Path(work["evaluator_labels_reference"]["path"]))
        != work["evaluator_labels_reference"]
    ):
        raise ValueError("evaluator seal drift")
    progress("cold_replay_after vault_unopened")
    return True
